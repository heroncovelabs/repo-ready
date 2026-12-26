import unittest

from repo_ready.http_cache_validator_d26o8a_047 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_000_000.0


def evaluate(request, response, *, shared, elapsed, **kwargs):
    return evaluate_cache(
        request,
        response,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        **kwargs,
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, Vary", private')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.errors, ())

    def test_first_occurrence_wins_and_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for header in ("max-age=-5", "max-age=1.5", "max-age=abc", "max-age", "max-age=", "max-age=٣"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(len(cc.errors), 1)
                self.assertTrue(cc.has_malformed_freshness)

    def test_malformed_directive_does_not_hide_others(self) -> None:
        cc = parse_cache_control("s-maxage=-1, stale-while-revalidate=x, public, max-age=30")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.public)
        self.assertEqual(len(cc.errors), 2)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 - 300), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_freshness_yields_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 300), 0)

    def test_current_age_rfc_formula(self) -> None:
        age = current_age(
            request_time=T0,
            response_time=T0 + 2,
            now=T0 + 12,
            date=T0 - 5,
            age_value=3,
        )
        # apparent_age=7, corrected_age_value=3+2=5 -> initial 7, resident 10.
        self.assertEqual(age, 17)

    def test_current_age_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=T0, response_time=T0, now=T0, age_value=-1)
        with self.assertRaises(ValueError):
            current_age(request_time=T0, response_time=T0, now=T0 - 1)


class TestEvaluateCache(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = evaluate(None, "max-age=60", shared=False, elapsed=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertTrue(decision.is_fresh)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(None, header, shared=True, elapsed=50).action, STORE_FRESH)
        self.assertEqual(evaluate(None, header, shared=False, elapsed=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, immutable, stale-while-revalidate=60"),
            ("no-store", "public, max-age=600"),
            (None, "no-cache, NO-STORE"),
        ):
            with self.subTest(request=request, response=response):
                for shared in (True, False):
                    decision = evaluate(request, response, shared=shared, elapsed=1)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(evaluate(None, header, shared=True, elapsed=1).action, BYPASS)
        self.assertEqual(evaluate(None, header, shared=False, elapsed=1).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = evaluate(None, "no-cache, max-age=600", shared=False, elapsed=1)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(None, header, shared=False, elapsed=59).action, STORE_FRESH)
        self.assertEqual(evaluate(None, header, shared=False, elapsed=75).action, SERVE_STALE)
        self.assertEqual(evaluate(None, header, shared=False, elapsed=90).action, SERVE_STALE)
        self.assertEqual(evaluate(None, header, shared=False, elapsed=91).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(evaluate(None, "max-age=60", shared=False, elapsed=61).action, REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        header = "max-age=600, stale-while-revalidate=60"
        self.assertEqual(evaluate("no-cache", header, shared=True, elapsed=10).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=5", header, shared=True, elapsed=10).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=50", header, shared=True, elapsed=10).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(evaluate("no-cache", header, shared=False, elapsed=10).action, STORE_FRESH)
        self.assertEqual(evaluate("no-cache", header, shared=False, elapsed=700).action, REVALIDATE)

    def test_malformed_headers_are_handled_safely(self) -> None:
        decision = evaluate("max-age=oops", "max-age=-60, stale-while-revalidate=30", shared=False, elapsed=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(len(decision.reasons), 3)
        self.assertTrue(decision.reasons[0].startswith("request max-age"))
        self.assertTrue(decision.reasons[1].startswith("response max-age"))

    def test_malformed_swr_is_ignored(self) -> None:
        decision = evaluate(None, "max-age=60, stale-while-revalidate=1e3", shared=False, elapsed=70)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "Max-Age=60, S-MaxAge=30, Stale-While-Revalidate=10")
        first = evaluate(*args, shared=True, elapsed=35)
        self.assertEqual(first, evaluate(*args, shared=True, elapsed=35))
        self.assertEqual(first.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
