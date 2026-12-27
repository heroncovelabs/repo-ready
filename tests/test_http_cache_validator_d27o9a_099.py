import unittest

from repo_ready.http_cache_validator_d27o9a_099 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        for header in (None, "", " , ,", []):
            with self.subTest(header=header):
                self.assertEqual(parse_cache_control(header), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_malformed_delta_seconds_recorded_without_raising(self) -> None:
        for value in ("-5", "1.5", "abc", "", "١٢", "5s", "+5"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))
                self.assertTrue(cc.public)

    def test_missing_argument_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-1")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestAge(unittest.TestCase):
    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-1"))

    def test_parse_age_ignores_invalid_values(self) -> None:
        self.assertEqual(parse_age("30"), 30)
        self.assertEqual(parse_age("30, 50"), 30)
        self.assertEqual(parse_age("-3"), 0)
        self.assertEqual(parse_age("3.5"), 0)
        self.assertEqual(parse_age(None), 0)

    def test_current_age_rfc_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1100,
            date_value=995,
            age_value="10",
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident = 98
        self.assertEqual(age, 110)

    def test_current_age_with_apparent_age_dominant(self) -> None:
        age = current_age(request_time=0, response_time=0, now=5, date_value=-50)
        self.assertEqual(age, 55)

    def test_current_age_malformed_age_header_ignored(self) -> None:
        age = current_age(request_time=0, response_time=0, now=7, age_value="-9")
        self.assertEqual(age, 7)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_max_age_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=ten", shared=False), 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide_cache_action("max-age=60", age=60, shared=False)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_s_maxage_override_in_decisions(self) -> None:
        header = "max-age=10, s-maxage=100"
        shared = decide_cache_action(header, age=50, shared=True)
        private = decide_cache_action(header, age=50, shared=False)
        self.assertEqual(shared.action, CacheAction.STORE_FRESH)
        self.assertEqual(private.action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, no-cache, stale-while-revalidate=60, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide_cache_action(header, age=0, shared=shared)
                self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action(
            "max-age=600", age=0, shared=False, request="No-Store"
        )
        self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_response_bypasses_only_shared_cache(self) -> None:
        header = "private, max-age=60"
        shared = decide_cache_action(header, age=0, shared=True)
        private = decide_cache_action(header, age=0, shared=False)
        self.assertEqual(shared.action, CacheAction.BYPASS)
        self.assertEqual(private.action, CacheAction.STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        response = decide_cache_action("no-cache, max-age=60", age=0, shared=False)
        request = decide_cache_action(
            "max-age=60", age=0, shared=False, request="no-cache"
        )
        self.assertEqual(response.action, CacheAction.REVALIDATE)
        self.assertEqual(request.action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        expected = {
            59: CacheAction.STORE_FRESH,
            60: CacheAction.SERVE_STALE,
            89: CacheAction.SERVE_STALE,
            90: CacheAction.REVALIDATE,
        }
        for age, action in expected.items():
            with self.subTest(age=age):
                decision = decide_cache_action(header, age=age, shared=False)
                self.assertEqual(decision.action, action)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        decision = decide_cache_action(
            "max-age=60, stale-while-revalidate=30",
            age=70,
            shared=False,
            request="no-cache",
        )
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_stale_while_revalidate_never_serves_stale(self) -> None:
        decision = decide_cache_action(
            "max-age=60, stale-while-revalidate=1.5", age=70, shared=False
        )
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_max_age_revalidates(self) -> None:
        for header in ("max-age=-60", "max-age=6O", "max-age=", "MAX-AGE"):
            with self.subTest(header=header):
                decision = decide_cache_action(header, age=0, shared=False)
                self.assertEqual(decision.action, CacheAction.REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_request_max_age(self) -> None:
        fresh = decide_cache_action(
            "max-age=600", age=30, shared=False, request="max-age=60"
        )
        too_old = decide_cache_action(
            "max-age=600", age=90, shared=False, request="max-age=60"
        )
        malformed = decide_cache_action(
            "max-age=600", age=1, shared=False, request="max-age=-1"
        )
        self.assertEqual(fresh.action, CacheAction.STORE_FRESH)
        self.assertEqual(too_old.action, CacheAction.REVALIDATE)
        self.assertEqual(malformed.action, CacheAction.REVALIDATE)

    def test_immutable_ignores_reload_but_not_forced_reload(self) -> None:
        header = "max-age=600, immutable"
        reload = decide_cache_action(header, age=30, shared=False, request="max-age=0")
        forced = decide_cache_action(header, age=30, shared=False, request="no-cache")
        self.assertEqual(reload.action, CacheAction.STORE_FRESH)
        self.assertEqual(forced.action, CacheAction.REVALIDATE)

    def test_negative_age_is_clamped(self) -> None:
        decision = decide_cache_action("max-age=10", age=-5, shared=False)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide_cache_action(cc, age=70, shared=True)
        second = decide_cache_action(cc, age=70, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
