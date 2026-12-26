import unittest

from repo_ready.http_cache_validator_d26o8a_023 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide,
    freshness_lifetime,
    parse_age,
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", no-cache')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_malformed_values_are_rejected_without_crashing(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_or_empty_values_are_malformed(self) -> None:
        cc = parse_cache_control('max-age, s-maxage=, stale-while-revalidate=""')
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))


class TestParseAge(unittest.TestCase):
    def test_valid_and_list_values(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        self.assertEqual(parse_age("7, 99"), 7)

    def test_invalid_values_are_ignored(self) -> None:
        for value in (None, "", "-3", "2.5", "soon"):
            with self.subTest(value=value):
                self.assertEqual(parse_age(value), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(
            age_value=10, date_value=100, request_time=98, response_time=102, now=150
        )
        # corrected_initial_age = max(2, 10 + 4) = 14; resident_time = 48.
        self.assertEqual(age, 62)

    def test_apparent_age_dominates(self) -> None:
        age = compute_current_age(
            age_value=0, date_value=50, request_time=100, response_time=100, now=110
        )
        self.assertEqual(age, 60)

    def test_clock_skew_is_clamped(self) -> None:
        age = compute_current_age(
            age_value=0, date_value=200, request_time=105, response_time=100, now=90
        )
        self.assertEqual(age, 0)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", 30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_s_maxage_override(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, 120, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=60"
        self.assertEqual(decide(header, 0, shared=False).action, BYPASS)
        self.assertEqual(
            decide("max-age=600", 0, shared=True, request_cache_control="no-store").action,
            BYPASS,
        )
        self.assertEqual(decide("No-Store, no-cache", 0, shared=True).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", 0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", 0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", 0, shared=False).action, REVALIDATE)
        self.assertEqual(
            decide("max-age=60", 0, shared=False, request_cache_control="no-cache").action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, 60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, 89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, 90, shared=False).action, REVALIDATE)

    def test_no_cache_disables_stale_while_revalidate(self) -> None:
        header = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 70, shared=False).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(
            decide("max-age=600", 120, shared=False, request_cache_control="max-age=0").action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(
                "max-age=600, immutable", 120, shared=False, request_cache_control="max-age=0"
            ).action,
            STORE_FRESH,
        )

    def test_malformed_headers_fall_back_safely(self) -> None:
        self.assertEqual(decide("max-age=-1", 0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=abc, s-maxage=60", 10, shared=True).action, STORE_FRESH)
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=-5", 61, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60", 30, shared=False, request_cache_control="max-age=1.5").action,
            STORE_FRESH,
        )
        self.assertEqual(decide(",,=,max-age==,", 0, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "S-MAXAGE=10, stale-while-revalidate=5"
        self.assertEqual(decide(header, 12, shared=True), decide(header, 12, shared=True))


if __name__ == "__main__":
    unittest.main()
