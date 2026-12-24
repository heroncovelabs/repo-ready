import unittest

from repo_ready.http_cache_validator_m23_d05 import (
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

T0 = 1_000_000.0


def evaluate(response, *, age=0, shared=False, **kwargs):
    """Evaluate a response received at ``T0`` and now ``age`` seconds old."""
    return evaluate_cache(
        response,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + age,
        **kwargs,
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, must-understand"), CacheControl())

    def test_large_values_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_rejects_negative_non_integer_and_missing_values(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age", "max-age="):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for value in (None, "", "-3", "+3", "1e3", "4.0"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = evaluate("max-age=-10", age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("ignored malformed response max-age directive", decision.reasons)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        self.assertEqual(evaluate("max-age=60, s-maxage=x", shared=True).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=60, s-maxage=x", shared=False).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = evaluate("max-age=10, stale-while-revalidate=1.5", age=12)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(request_time=T0, response_time=T0, now=T0 + 5, age_header="-7")
        self.assertEqual(age, 5)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = evaluate('max-age="=,=", "", ==, s-maxage=-0', shared=True)
        self.assertIn(decision.action, (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS))


class FreshnessAndAgeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date_value=T0, expires_value=T0 + 300), 300
        )
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_current_age_per_rfc_9111(self) -> None:
        age = current_age(
            request_time=T0,
            response_time=T0 + 2,
            now=T0 + 12,
            date_value=T0 - 5,
            age_header="3",
        )
        # apparent_age = 7, corrected_age_value = 3 + 2; initial = 7, resident = 10.
        self.assertEqual(age, 17)


class EvaluateCacheTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = evaluate("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))
        self.assertTrue(decision.is_fresh)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(evaluate(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        header = "public, max-age=600, immutable, stale-while-revalidate=60, no-store"
        self.assertEqual(evaluate(header).action, BYPASS)
        self.assertEqual(evaluate("no-cache, no-store").action, BYPASS)
        self.assertEqual(
            evaluate("max-age=600", request_cache_control="no-store").action, BYPASS
        )

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(evaluate("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(evaluate("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(evaluate("no-cache, max-age=600").action, REVALIDATE)
        self.assertEqual(
            evaluate("max-age=600", request_cache_control="No-Cache").action, REVALIDATE
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(
            evaluate("max-age=600", age=30, request_cache_control="max-age=10").action,
            REVALIDATE,
        )
        self.assertEqual(
            evaluate("max-age=600", age=5, request_cache_control="max-age=10").action,
            STORE_FRESH,
        )

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        decision = evaluate(
            "max-age=600, immutable", age=30, request_cache_control="no-cache"
        )
        self.assertEqual(decision.action, STORE_FRESH)
        stale = evaluate("max-age=10, immutable", age=30, request_cache_control="no-cache")
        self.assertEqual(stale.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, age=59).action, STORE_FRESH)
        self.assertEqual(evaluate(header, age=60).action, SERVE_STALE)
        self.assertEqual(evaluate(header, age=89).action, SERVE_STALE)
        self.assertEqual(evaluate(header, age=90).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(evaluate("max-age=60", age=61).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        kwargs = {"age": 70, "shared": True, "request_cache_control": "max-age=x"}
        header = "s-maxage=60, stale-while-revalidate=20"
        self.assertEqual(evaluate(header, **kwargs), evaluate(header, **kwargs))
        self.assertEqual(evaluate(header, **kwargs).action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
