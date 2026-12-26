import unittest

from repo_ready.http_cache_validator_d26o8a_074 import (
    BYPASS,
    MAX_DELTA_SECONDS,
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
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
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
        self.assertEqual(parse_cache_control("  , ,"), CacheControl())

    def test_quoted_values_and_qualified_no_cache(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.errors, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)
        cc = parse_cache_control("max-age=-1, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.has_error("max-age"))

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, x-custom=1, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for raw in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}, s-maxage={raw}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertTrue(cc.has_error("max-age"))
                self.assertTrue(cc.has_error("s-maxage"))

    def test_directive_without_value_is_rejected(self) -> None:
        cc = parse_cache_control("stale-while-revalidate, max-age")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.has_error("stale-while-revalidate"))
        self.assertTrue(cc.has_error("max-age"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,"unterminated, max-age==3, ;;')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-5", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        self.assertEqual(decide("s-maxage=1.5, max-age=600", shared=True, age=1).action, REVALIDATE)
        self.assertEqual(decide("s-maxage=1.5, max-age=600", shared=False, age=1).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=abc", shared=False, age=10).action, STORE_FRESH)

    def test_non_string_header_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_s_maxage_override_in_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(header, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age=120).action, REVALIDATE)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(date=100, request_time=98, response_time=102, now=150, age_value=10)
        # corrected_initial_age = max(102 - 100, 10 + 4) = 14; resident = 48.
        self.assertEqual(age, 62)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(current_age(date=50, request_time=100, response_time=100, now=100), 50)
        self.assertEqual(current_age(date=200, request_time=100, response_time=100, now=110), 10)

    def test_rejects_non_numeric_times(self) -> None:
        with self.assertRaises(TypeError):
            current_age(date="0", request_time=0, response_time=0, now=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            current_age(date=float("nan"), request_time=0, response_time=0, now=0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("public, max-age=60", shared=True, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, no-cache, max-age=600, immutable, stale-while-revalidate=60"
        self.assertEqual(decide(header, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(header, shared=False, age=0).action, BYPASS)
        self.assertEqual(decide("max-age=600", "No-Store", shared=False, age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "no-cache", shared=False, age=0).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=10", shared=False, age=20).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", shared=False, age=20).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, age=70).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", shared=True, age=61).action, REVALIDATE)
        self.assertEqual(decide(None, shared=True, age=0).action, REVALIDATE)

    def test_fresh_immutable_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, "no-cache", shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide(header, "no-cache", shared=False, age=700).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = decide(*args, shared=True, age=75)
        self.assertEqual(first, decide(*args, shared=True, age=75))
        self.assertEqual(first.action, SERVE_STALE)
        self.assertTrue(first.reasons)


if __name__ == "__main__":
    unittest.main()
