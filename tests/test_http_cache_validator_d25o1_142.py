import unittest

from repo_ready.http_cache_validator_d25o1_142 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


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
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_missing_or_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('max-age="10", private="Set-Cookie", foo=bar')
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_huge_delta_seconds_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "²"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))
                self.assertTrue(cc.public)

    def test_directive_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,"max-age=",;;, max-age=7')
        self.assertEqual(cc.max_age, 7)

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide("max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        self.assertEqual(
            decide("max-age=60, s-maxage=x", age=1, shared=True).action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=60, s-maxage=x", age=1, shared=False).action, STORE_FRESH
        )

    def test_malformed_request_max_age_revalidates(self) -> None:
        decision = decide("max-age=60", "max-age=soon", age=1, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_in_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=300, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=300, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age(self) -> None:
        age = current_age(
            date_value=100, request_time=98, response_time=102, now=150, age_value=10
        )
        # corrected_initial_age = max(2, 10 + 4) = 14; resident_time = 48
        self.assertEqual(age, 62)

    def test_current_age_ignores_clock_skew(self) -> None:
        age = current_age(date_value=200, request_time=100, response_time=100, now=105)
        self.assertEqual(age, 5)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, stale-while-revalidate=60, immutable, no-cache"
        self.assertEqual(decide(header, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide("max-age=600", "no-store", age=0, shared=True).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH
        )
        self.assertEqual(
            decide("public, max-age=60", age=0, shared=True).action, STORE_FRESH
        )

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "no-cache", age=0, shared=False).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=5", age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-age=50", age=10, shared=False).action, STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, "no-cache", age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, "max-age=0", age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=600, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, age=110, shared=False).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        header = "Max-Age=60, Stale-While-Revalidate=30"
        self.assertEqual(
            decide(header, age=70, shared=True), decide(header, age=70, shared=True)
        )


if __name__ == "__main__":
    unittest.main()
