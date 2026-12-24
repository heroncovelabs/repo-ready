import unittest

from repo_ready.http_cache_validator_m23_d05 import (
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


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Public, MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=5", "max-age=500, public"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.public)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="', "=,=,", "max-age=abc", 'max-age="1 0"', "max-age=+3"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide("max-age=ten", 0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_first_occurrence_is_not_replaced(self) -> None:
        cc = parse_cache_control("max-age=-1, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(freshness_lifetime(cc), 0)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=60", 0, request="max-age=-1")
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_swr_is_not_used(self) -> None:
        self.assertEqual(decide("max-age=10, stale-while-revalidate=x", 15).action, REVALIDATE)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        self.assertIsNone(parse_age("-1"))
        self.assertIsNone(parse_age("4.2"))
        self.assertIsNone(parse_age(None))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, 120, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public")), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(
            age_value=10, date_value=1000, request_time=1000, response_time=1002, now=1050
        )
        # corrected_initial_age = max(2, 10 + 2) = 12; resident_time = 48.
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = compute_current_age(
            age_value=0, date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_current_age(
                age_value=-1, date_value=0, request_time=0, response_time=0, now=0
            )
        with self.assertRaises(ValueError):
            compute_current_age(
                age_value=0, date_value=0, request_time=5, response_time=1, now=10
            )
        with self.assertRaises(TypeError):
            compute_current_age(
                age_value=1.5, date_value=0, request_time=0, response_time=0, now=0  # type: ignore[arg-type]
            )


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", 30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_at_lifetime_boundary(self) -> None:
        self.assertEqual(decide("max-age=60", 60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, no-cache, stale-while-revalidate=60, immutable, public"
        for shared in (False, True):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, 0, shared=shared).action, BYPASS)
        self.assertEqual(decide("max-age=600", 0, request="No-Store").action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", 0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", 0).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", 0).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", 0, request="no-cache").action, REVALIDATE)

    def test_immutable_fresh_ignores_request_no_cache(self) -> None:
        self.assertEqual(decide("max-age=60, immutable", 10, request="no-cache").action, STORE_FRESH)
        self.assertEqual(decide("max-age=60, immutable", 70, request="no-cache").action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", 100, request="max-age=50").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", 40, request="max-age=50").action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 59).action, STORE_FRESH)
        self.assertEqual(decide(header, 75).action, SERVE_STALE)
        self.assertEqual(decide(header, 90).action, SERVE_STALE)
        self.assertEqual(decide(header, 91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, must-revalidate", 70).action, REVALIDATE
        )
        self.assertEqual(
            decide("s-maxage=60, stale-while-revalidate=30", 70, shared=True).action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, proxy-revalidate", 70, shared=True).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, proxy-revalidate", 70).action,
            SERVE_STALE,
        )

    def test_accepts_parsed_directives_and_is_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, 10), decide("max-age=60", 10))

    def test_rejects_negative_current_age(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", -1)


if __name__ == "__main__":
    unittest.main()
