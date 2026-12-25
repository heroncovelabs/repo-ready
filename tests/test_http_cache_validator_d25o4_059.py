import unittest

from repo_ready.http_cache_validator_d25o4_059 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_directives_are_rejected_as_stale(self) -> None:
        for value in ("-5", "1.5", "abc", "", " 10s", '"-1"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertEqual(cc.invalid, frozenset({"max-age"}))
                self.assertEqual(cc.max_age, 0)

    def test_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-1, public")
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))
        self.assertTrue(cc.public)

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,"unterminated, max-age=5')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide_cache_action("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_swr_does_not_serve_stale(self) -> None:
        decision = decide_cache_action(
            "max-age=10, stale-while-revalidate=1.5", age=11, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(parse_age("-3"), 0)
        self.assertEqual(parse_age("abc"), 0)
        self.assertEqual(parse_age(-3), 0)
        self.assertEqual(parse_age("7, 9"), 7)
        self.assertEqual(parse_age(None), 0)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=False, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(None, shared=False, date=1000, expires=900), 0)
        self.assertEqual(
            freshness_lifetime("max-age=5", shared=False, date=1000, expires=1600), 5
        )

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(date=100, request_time=98, response_time=102, now=150, age="10")
        # corrected_initial_age = max(2, 10 + 4) = 14; resident_time = 48
        self.assertEqual(age, 62)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(current_age(date=50, request_time=100, response_time=100, now=110), 60)
        self.assertEqual(current_age(date=200, request_time=100, response_time=100, now=100), 0)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))
        self.assertIn(decision.action, ACTIONS)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_cache_action(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=120, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, public", None),
            ("max-age=600, stale-while-revalidate=60", "no-store"),
            ("no-cache, no-store", "no-cache"),
        ):
            with self.subTest(response=response, request=request):
                decision = decide_cache_action(response, request, age=0, shared=False)
                self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide_cache_action(header, age=0, shared=False).action, STORE_FRESH)

    def test_authorized_request_in_shared_cache(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60", age=0, shared=True, authorized=True).action,
            BYPASS,
        )
        self.assertEqual(
            decide_cache_action(
                "public, max-age=60", age=0, shared=True, authorized=True
            ).action,
            STORE_FRESH,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=75, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=90, shared=False).action, REVALIDATE)

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_cache_action(header, age=70, shared=False).action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=70, shared=True).action, REVALIDATE)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action("no-cache, max-age=600", age=0, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "No-Cache", age=0, shared=False).action,
            REVALIDATE,
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=30", age=60, shared=False).action,
            REVALIDATE,
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(
            decide_cache_action(header, "no-cache", age=10, shared=False).action, STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action(header, "no-cache", age=700, shared=False).action, REVALIDATE
        )

    def test_accepts_parsed_directives(self) -> None:
        decision = decide_cache_action(
            parse_cache_control("max-age=60"), CacheControl(), age=5, shared=True
        )
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
