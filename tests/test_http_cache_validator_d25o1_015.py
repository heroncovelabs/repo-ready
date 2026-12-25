import unittest

from repo_ready.http_cache_validator_d25o1_015 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

# Response received instantly at t=1000 with a matching Date header.
TIMING = {"request_time": 1000, "response_time": 1000, "date": 1000}


def evaluate(response_header, *, age, **kwargs):
    return evaluate_cache(response_header, now=1000 + age, **TIMING, **kwargs)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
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

    def test_quoted_field_lists_and_values(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, Vary", max-age="30", community="x"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, ())

    def test_malformed_delta_seconds_are_reported(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate, public")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.public)

    def test_repeated_delta_directive_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_rejects_non_string_header(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)


class ParseDeltaSecondsTest(unittest.TestCase):
    def test_valid_values(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "42" '), 42)

    def test_clamps_huge_values(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 30), 2**31)

    def test_malformed_values(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", "1e3", "+5", '""', "٣"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=160, expires=100), 0)

    def test_no_freshness_information_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_malformed_max_age_is_stale_even_with_expires(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=1000), 0)

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 20.
        age = current_age(request_time=1000, response_time=1002, now=1022, date=997, age_header="10")
        self.assertEqual(age, 32)

    def test_apparent_age_wins_when_larger(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=110, date=50), 60)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-3", "abc", "1.5"):
            with self.subTest(header=header):
                self.assertEqual(current_age(request_time=100, response_time=100, now=105, age_header=header), 5)

    def test_clock_skew_does_not_give_negative_apparent_age(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=200), 0)


class EvaluateCacheTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = evaluate("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertTrue(decision.fresh)

    def test_stale_response_is_revalidated(self) -> None:
        decision = evaluate("max-age=60", age=60)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.fresh)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(evaluate(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(evaluate(header, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(evaluate("max-age=600", age=0, request_header="No-Store").action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(evaluate("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(evaluate("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(evaluate("no-cache, max-age=600", age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, age=59).action, STORE_FRESH)
        self.assertEqual(evaluate(header, age=75).action, SERVE_STALE)
        self.assertEqual(evaluate(header, age=90).action, SERVE_STALE)
        self.assertEqual(evaluate(header, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_request_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, age=70, request_header="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_s_maxage_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, age=70, shared=True).action, REVALIDATE)

    def test_request_directives_force_revalidation_while_fresh(self) -> None:
        self.assertEqual(evaluate("max-age=600", age=10, request_header="no-cache").action, REVALIDATE)
        self.assertEqual(evaluate("max-age=600", age=10, request_header="max-age=5").action, REVALIDATE)
        self.assertEqual(evaluate("max-age=600", age=10, request_header="max-age=10").action, STORE_FRESH)

    def test_immutable_response_ignores_request_revalidation_while_fresh(self) -> None:
        decision = evaluate("max-age=600, immutable", age=10, request_header="no-cache, max-age=0")
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(evaluate("max-age=600, immutable", age=600).action, REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        decision = evaluate("max-age=-1, stale-while-revalidate=abc", age=0, age_header="1.5")
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed max-age directive ignored", decision.reasons)
        self.assertIn("malformed stale-while-revalidate directive ignored", decision.reasons)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = evaluate("max-age=60", age=10, request_header="max-age=soon")
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("malformed max-age directive ignored", decision.reasons)

    def test_garbage_header_is_handled(self) -> None:
        self.assertEqual(evaluate(',,=, "unterminated, max-age==5', age=0).action, REVALIDATE)

    def test_expires_header_supplies_freshness(self) -> None:
        self.assertEqual(evaluate(None, age=10, expires=1060).action, STORE_FRESH)

    def test_decision_is_deterministic(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, age=70), evaluate(header, age=70))


if __name__ == "__main__":
    unittest.main()
