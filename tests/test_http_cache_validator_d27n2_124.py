import unittest

from repo_ready.http_cache_validator_d27n2_124 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Foo", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=5").max_age, 5)


class MalformedDirectiveTest(unittest.TestCase):
    def test_parse_delta_seconds_rejects_malformed(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", " 5", "+5", "²"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_values_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_invalid_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=abc", current_age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_unterminated_quote_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertEqual(cc.invalid, ("max-age",))
        self.assertFalse(cc.no_store)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(header, current_age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, current_age=120, shared=False).action, REVALIDATE)

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_formula(self) -> None:
        age = compute_current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1065, age_value=10
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 60.
        self.assertEqual(age, 73)

    def test_apparent_age_dominates(self) -> None:
        age = compute_current_age(date_value=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_clock_skew_is_clamped(self) -> None:
        age = compute_current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)

    def test_rejects_negative_age_value(self) -> None:
        with self.assertRaises(ValueError):
            compute_current_age(
                date_value=0, request_time=0, response_time=0, now=0, age_value=-1
            )


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", current_age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide("max-age=60", current_age=60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        self.assertEqual(decide(header, current_age=0).action, BYPASS)
        self.assertEqual(decide(header, current_age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("max-age=600", current_age=0, request="no-store").action, BYPASS)
        self.assertEqual(decide("no-cache, no-store", current_age=0).action, BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        self.assertEqual(decide("private, max-age=60", current_age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", current_age=0).action, STORE_FRESH)

    def test_authorized_requests_in_shared_caches(self) -> None:
        self.assertEqual(
            decide("max-age=60", current_age=0, shared=True, authorized=True).action, BYPASS
        )
        self.assertEqual(
            decide("public, max-age=60", current_age=0, shared=True, authorized=True).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide("max-age=60", current_age=0, authorized=True).action, STORE_FRESH
        )

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", current_age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, current_age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, current_age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, current_age=89).action, SERVE_STALE)
        self.assertEqual(decide(header, current_age=90).action, REVALIDATE)

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, current_age=70, request="no-cache").action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", current_age=30, request="max-age=10").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", current_age=5, request="max-age=10").action, STORE_FRESH)

    def test_immutable_skips_request_no_cache_while_fresh(self) -> None:
        self.assertEqual(
            decide("max-age=600, immutable", current_age=10, request="no-cache").action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide("max-age=600, immutable", current_age=600, request="no-cache").action,
            REVALIDATE,
        )
        self.assertEqual(decide("max-age=600", current_age=10, request="no-cache").action, REVALIDATE)

    def test_accepts_parsed_directives(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, current_age=0), decide("max-age=60", current_age=0))

    def test_rejects_negative_current_age(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", current_age=-1)


if __name__ == "__main__":
    unittest.main()
