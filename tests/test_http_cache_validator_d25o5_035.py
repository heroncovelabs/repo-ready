import unittest

from repo_ready.http_cache_validator_d25o5_035 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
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
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_name_lists(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.invalid, ())

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for raw in ("-1", "1.5", "abc", "", " 5", "+5", "²", None):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = evaluate(None, "max-age=abc", shared=False, age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = evaluate("max-age=oops", "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-3", "abc", "1.5"):
            with self.subTest(header=header):
                age = current_age(
                    date_value=100, request_time=100, response_time=100, now=110, age_header=header
                )
                self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(None, header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(evaluate(None, header, shared=False, age=50).action, REVALIDATE)

    def test_no_explicit_freshness_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1065, age_header="20"
        )
        # corrected_initial_age = max(5, 20 + 3) = 23; resident_time = 60.
        self.assertEqual(age, 83)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = evaluate(None, "max-age=60", shared=False, age=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(evaluate(None, "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(evaluate(None, header, shared=shared, age=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(evaluate("No-Store", "max-age=600", shared=False, age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(evaluate(None, header, shared=True, age=0).action, BYPASS)
        self.assertEqual(evaluate(None, header, shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(evaluate(None, "no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(evaluate("no-cache", "max-age=60", shared=False, age=1).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=0", "max-age=60", shared=False, age=1).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=5", "max-age=60", shared=False, age=5).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        decision = evaluate("no-cache", "max-age=60, immutable", shared=False, age=1)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(None, header, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(evaluate(None, header, shared=True, age=90).action, SERVE_STALE)
        self.assertEqual(evaluate(None, header, shared=False, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        swr = "stale-while-revalidate=30"
        self.assertEqual(
            evaluate(None, f"max-age=60, must-revalidate, {swr}", shared=False, age=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            evaluate(None, f"max-age=60, proxy-revalidate, {swr}", shared=True, age=70).action,
            REVALIDATE,
        )
        # s-maxage implies proxy-revalidate for shared caches only.
        header = f"max-age=60, s-maxage=60, {swr}"
        self.assertEqual(evaluate(None, header, shared=True, age=70).action, REVALIDATE)
        self.assertEqual(evaluate(None, header, shared=False, age=70).action, SERVE_STALE)

    def test_decide_is_deterministic(self) -> None:
        request = parse_cache_control("max-age=30")
        response = parse_cache_control("public, max-age=60")
        first = decide(request, response, shared=True, age=10)
        self.assertEqual(first, decide(request, response, shared=True, age=10))


if __name__ == "__main__":
    unittest.main()
