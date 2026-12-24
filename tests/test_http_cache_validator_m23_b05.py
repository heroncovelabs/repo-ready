import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_missing_header_is_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, frozenset())

    def test_tolerates_whitespace_and_empty_entries(self) -> None:
        cc = parse_cache_control(" ,  max-age = 10 ,, public ")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=1")
        self.assertEqual(cc, CacheControl(max_age=1))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(
            parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS
        )

    def test_non_string_header_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_marked_malformed(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed,
            frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
        )

    def test_missing_and_unicode_digit_values_are_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=²")
        self.assertEqual(cc.malformed, frozenset({"max-age", "s-maxage"}))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,"unterminated, max-age==3')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        decision = decide("max-age=ten", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide(
            "max-age=10, stale-while-revalidate=-30", age=15, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=60", "max-age=x", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("4.2"))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            date_value=1000,
            request_time=1002,
            response_time=1005,
            now=1100,
            age_value=10,
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident time = 95.
        self.assertEqual(age, 108)

    def test_apparent_age_used_when_larger(self) -> None:
        age = current_age(
            date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(
            date_value=2000, request_time=1010, response_time=1000, now=990
        )
        self.assertEqual(age, 0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(
                date_value=0, request_time=0, response_time=0, now=0, age_value=-1
            )
        with self.assertRaises(TypeError):
            current_age(
                date_value="0",  # type: ignore[arg-type]
                request_time=0,
                response_time=0,
                now=0,
            )


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        decision = decide("max-age=60", age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override_shared_vs_private(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600, immutable",
            "max-age=600, stale-while-revalidate=60, NO-STORE",
            "no-store, no-cache, public, s-maxage=600",
        ):
            for shared in (True, False):
                self.assertEqual(decide(header, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", "no-store", age=0, shared=False)
        self.assertEqual(decision.action, BYPASS)

    def test_private_response(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(header, age=0, shared=False).action, STORE_FRESH)

    def test_authorized_request_in_shared_cache(self) -> None:
        kwargs = {"age": 0, "shared": True, "has_authorization": True}
        self.assertEqual(decide("max-age=60", **kwargs).action, BYPASS)
        self.assertEqual(decide("public, max-age=60", **kwargs).action, STORE_FRESH)
        self.assertEqual(decide("s-maxage=60", **kwargs).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide("no-cache, max-age=600, immutable", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(
            decide("max-age=600", "no-cache", age=0, shared=False).action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=600", "max-age=10", age=20, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=600", "max-age=10", age=10, shared=False).action,
            STORE_FRESH,
        )

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        header = "max-age=600, immutable"
        fresh = decide(header, "no-cache", age=5, shared=False)
        stale = decide(header, "no-cache", age=600, shared=False)
        self.assertEqual(fresh.action, STORE_FRESH)
        self.assertEqual(stale.action, REVALIDATE)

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

    def test_stale_while_revalidate_does_not_override_request_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        decision = decide(header, "no-cache", age=70, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_header_revalidates(self) -> None:
        self.assertEqual(decide(None, age=0, shared=True).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        header = "public, max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            decide(header, age=75, shared=True), decide(header, age=75, shared=True)
        )

    def test_invalid_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)
        with self.assertRaises(TypeError):
            decide("max-age=60", age=True, shared=False)


if __name__ == "__main__":
    unittest.main()
