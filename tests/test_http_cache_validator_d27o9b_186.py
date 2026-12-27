import unittest

from repo_ready.http_cache_validator_d27o9b_186 import (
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


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_supported_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=120, stale-while-revalidate=30, immutable"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                immutable=True,
                public=True,
            ),
        )

    def test_flags(self) -> None:
        cc = parse_cache_control("no-cache, no-store, private")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PRIVATE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, max-age=5").max_age, 5)

    def test_quoted_delta_and_qualified_private(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)
        cc = parse_cache_control("max-age=abc, max-age=50")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_values_are_recorded_not_raised(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", " ", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_value(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('==,"unterminated, max-age=, ;;')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide("max-age=-60", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=1.5"
        self.assertEqual(decide(header, age=0, shared=True).action, REVALIDATE)
        self.assertEqual(decide(header, age=0, shared=False).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=60", "max-age=-1", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_swr_gives_no_window(self) -> None:
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=x", age=15, shared=False).action,
            REVALIDATE,
        )


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_cache_falls_back_to_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=60"), shared=True), 60)

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1100, age_value=10
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident = 95
        self.assertEqual(age, 108)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(date_value=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_date_in_future_clamps_apparent_age(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1010)
        self.assertEqual(age, 10)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=0, response_time=0, now=0, age_value=-1)
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=5, response_time=0, now=10)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.is_fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_stale_response_revalidates(self) -> None:
        decision = decide("max-age=60", age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, no-cache, max-age=600, stale-while-revalidate=60, immutable"
        self.assertEqual(decide(header, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(decide("max-age=600", "no-store", age=0, shared=False).action, BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide("no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "No-Cache", age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, age=110, shared=False).action, REVALIDATE)

    def test_request_max_age_forces_revalidation(self) -> None:
        header = "max-age=600"
        self.assertEqual(decide(header, "max-age=0", age=5, shared=False).action, REVALIDATE)
        self.assertEqual(decide(header, "max-age=10", age=5, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_max_age(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, "max-age=0", age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, "max-age=0", age=700, shared=False).action, REVALIDATE)

    def test_no_headers_revalidates(self) -> None:
        self.assertEqual(decide(None, age=0, shared=True).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        self.assertEqual(decide(*args, age=70, shared=True), decide(*args, age=70, shared=True))

    def test_rejects_negative_age(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
