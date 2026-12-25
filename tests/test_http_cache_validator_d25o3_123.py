import unittest

from repo_ready.http_cache_validator_d25o3_123 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_DIRECTIVES = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                private=True,
                public=True,
                immutable=True,
            ),
        )

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(" , ,"), NO_DIRECTIVES)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-ext=1, must-understand"), NO_DIRECTIVES)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_negative_fractional_empty_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate="
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_parse_delta_seconds_rejects_garbage(self) -> None:
        for value in ("-5", "abc", "1e3", "", " ", '"-1"', "+3", None):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_freshness_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=abc, stale-while-revalidate=600")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_DIRECTIVES, response, shared=False, age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=-10")
        response = parse_cache_control("max-age=60")
        decision = decide(request, response, shared=False, age=30)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        shared = decide(NO_DIRECTIVES, response, shared=True, age=120)
        private = decide(NO_DIRECTIVES, response, shared=False, age=120)
        self.assertEqual(shared.action, CacheAction.STORE_FRESH)
        self.assertEqual(shared.freshness_lifetime, 600)
        self.assertEqual(private.action, CacheAction.REVALIDATE)
        self.assertEqual(private.freshness_lifetime, 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(
            freshness_lifetime(NO_DIRECTIVES, shared=False, date=1000, expires=1300),
            300,
        )
        self.assertEqual(
            freshness_lifetime(NO_DIRECTIVES, shared=False, date=1000, expires=900),
            0,
        )

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=150, date=95, age_header="10"
        )
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=70)
        self.assertEqual(age, 30)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(
            request_time=100, response_time=100, now=110, age_header="-50"
        )
        self.assertEqual(age, 10)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "public, max-age=600, immutable, stale-while-revalidate=60, no-store"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(NO_DIRECTIVES, response, shared=shared, age=0)
                self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600")
        decision = decide(request, response, shared=False, age=0)
        self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        shared = decide(NO_DIRECTIVES, response, shared=True, age=0)
        private = decide(NO_DIRECTIVES, response, shared=False, age=0)
        self.assertEqual(shared.action, CacheAction.BYPASS)
        self.assertEqual(private.action, CacheAction.STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        response = parse_cache_control("no-cache, max-age=600, immutable")
        decision = decide(NO_DIRECTIVES, response, shared=False, age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        plain = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide(request, plain, shared=False, age=10).action,
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            decide(request, immutable, shared=False, age=10).action,
            CacheAction.STORE_FRESH,
        )

    def test_request_max_age_exceeded_revalidates(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=600")
        decision = decide(request, response, shared=False, age=10)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        expected = {
            59: CacheAction.STORE_FRESH,
            60: CacheAction.SERVE_STALE,
            89: CacheAction.SERVE_STALE,
            90: CacheAction.REVALIDATE,
        }
        for age, action in expected.items():
            with self.subTest(age=age):
                decision = decide(NO_DIRECTIVES, response, shared=False, age=age)
                self.assertEqual(decision.action, action)
                self.assertEqual(decision.current_age, age)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("s-maxage=30, max-age=10")
        first = decide(NO_DIRECTIVES, response, shared=True, age=20)
        second = decide(NO_DIRECTIVES, response, shared=True, age=20)
        self.assertEqual(first, second)
        self.assertEqual(first.action.value, "store_fresh")


if __name__ == "__main__":
    unittest.main()
