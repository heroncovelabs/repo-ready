import unittest

from repo_ready.http_cache_validator_d25o1_103 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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

    def test_missing_header_is_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_multiple_field_lines_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments_and_commas_in_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=3"), CacheControl(max_age=3))

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", "+5", "٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_age_directive_without_argument_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in (",,,", "=", '"unterminated, max-age=5', "max-age==5", ";;"):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "7" '), 7)
        self.assertIsNone(parse_delta_seconds("-7"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = evaluate_cache("max-age=-60", current_age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        decision = evaluate_cache("max-age=10, stale-while-revalidate=x", current_age=15)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_in_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_directives_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(
            date=1000, request_time=1001, response_time=1003, now=1050, age_header="10"
        )
        # corrected_initial_age = max(3, 10 + 2) = 12; resident_time = 47
        self.assertEqual(age, 59)

    def test_apparent_age_used_when_larger(self) -> None:
        age = compute_current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = compute_current_age(
            date=1000, request_time=1000, response_time=1000, now=1005, age_header="-30"
        )
        self.assertEqual(age, 5)

    def test_clock_skew_never_produces_negative_age(self) -> None:
        age = compute_current_age(date=2000, request_time=1000, response_time=1000, now=900)
        self.assertEqual(age, 0)


class TestEvaluateCache(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = evaluate_cache("max-age=60", current_age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(evaluate_cache("max-age=60", current_age=60).action, REVALIDATE)

    def test_s_maxage_override_shared_vs_private(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate_cache(header, current_age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(evaluate_cache(header, current_age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600",
            "max-age=600, no-cache, NO-STORE",
            "no-store, immutable, max-age=600, stale-while-revalidate=60",
        ):
            with self.subTest(header=header):
                self.assertEqual(evaluate_cache(header, current_age=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = evaluate_cache("max-age=600", "no-store", current_age=0)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "request no-store")

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(evaluate_cache(header, current_age=0, shared=True).action, BYPASS)
        self.assertEqual(evaluate_cache(header, current_age=0, shared=False).action, STORE_FRESH)

    def test_public_response_cached_in_shared_cache(self) -> None:
        decision = evaluate_cache("public, max-age=60", current_age=0, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(evaluate_cache("no-cache, max-age=600", current_age=0).action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        decision = evaluate_cache("max-age=600, immutable", "no-cache", current_age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_forces_revalidation(self) -> None:
        decision = evaluate_cache("max-age=600", "max-age=0", current_age=5)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(evaluate_cache("max-age=600", "max-age=10", current_age=5).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_max_age(self) -> None:
        decision = evaluate_cache("max-age=600, immutable", "max-age=0", current_age=5)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate_cache(header, current_age=59).action, STORE_FRESH)
        self.assertEqual(evaluate_cache(header, current_age=60).action, SERVE_STALE)
        self.assertEqual(evaluate_cache(header, current_age=89).action, SERVE_STALE)
        self.assertEqual(evaluate_cache(header, current_age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(evaluate_cache(header, current_age=70, shared=True).action, SERVE_STALE)
        self.assertEqual(evaluate_cache(header, current_age=70, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "MAX-AGE=60, stale-while-revalidate=30"
        decisions = {evaluate_cache(header, current_age=75) for _ in range(5)}
        self.assertEqual(len(decisions), 1)

    def test_negative_current_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_cache("max-age=60", current_age=-1)


if __name__ == "__main__":
    unittest.main()
