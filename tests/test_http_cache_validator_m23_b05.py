import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    evaluate,
    parse_age,
    parse_cache_control,
)


def _evaluate(request, response, *, shared=False, now=100.0, **kwargs):
    kwargs.setdefault("request_time", 0.0)
    kwargs.setdefault("response_time", 0.0)
    return evaluate(request, response, shared=shared, now=now, **kwargs)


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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_values_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        for raw in ("-1", "1.5", "abc", "", "1e3", " ", '"-5"', "+3"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_argument_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = _evaluate(None, "max-age=-10", now=0.0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIn("malformed response directive: max-age", decision.reasons)

    def test_malformed_s_maxage_in_shared_cache_is_stale(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=1.5")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 600)

    def test_malformed_age_header_ignored(self) -> None:
        for raw in ("-3", "abc", "2.5", None):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_age(raw))
                decision = _evaluate(None, "max-age=60", now=10.0, age_header=raw)
                self.assertEqual(decision.current_age, 10)
        self.assertEqual(parse_age("42"), 42)

    def test_malformed_request_max_age_ignored(self) -> None:
        decision = _evaluate("max-age=oops", "max-age=60", now=10.0)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("malformed request directive: max-age", decision.reasons)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = _evaluate('"=,,=max-age==5,"unterminated', "=;=,\\", now=0.0)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        response = "max-age=60, s-maxage=300"
        self.assertEqual(_evaluate(None, response, shared=True).action, STORE_FRESH)
        self.assertEqual(_evaluate(None, response, shared=False).action, REVALIDATE)

    def test_expires_minus_date_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            compute_freshness_lifetime(cc, shared=True, date=1000, expires=1600), 600
        )
        self.assertEqual(
            compute_freshness_lifetime(cc, shared=True, date=1000, expires=900), 0
        )
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=102, now=150, date=95, age=10
        )
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48.
        self.assertEqual(age, 60)

    def test_apparent_age_dominates_and_clock_skew_clamped(self) -> None:
        self.assertEqual(
            compute_current_age(request_time=0, response_time=0, now=5, date=-20), 25
        )
        self.assertEqual(
            compute_current_age(request_time=0, response_time=0, now=5, date=30), 5
        )


class TestDecisions(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = _evaluate(None, "max-age=600")
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 600)
        self.assertEqual(decision.current_age, 100)
        self.assertTrue(decision.is_fresh)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, public, immutable"),
            (None, "no-cache, no-store"),
            ("no-store", "max-age=600"),
            ("NO-STORE, no-cache", "stale-while-revalidate=999"),
        ):
            with self.subTest(request=request, response=response):
                for shared in (True, False):
                    decision = _evaluate(request, response, shared=shared)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(
            _evaluate(None, "private, max-age=600", shared=True).action, BYPASS
        )
        self.assertEqual(
            _evaluate(None, "private, max-age=600", shared=False).action, STORE_FRESH
        )

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(_evaluate(None, "no-cache, max-age=600").action, REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(_evaluate("no-cache", "max-age=600").action, REVALIDATE)
        self.assertEqual(
            _evaluate("no-cache", "max-age=600, immutable").action, STORE_FRESH
        )

    def test_request_max_age_exceeded(self) -> None:
        self.assertEqual(_evaluate("max-age=50", "max-age=600").action, REVALIDATE)
        self.assertEqual(_evaluate("max-age=500", "max-age=600").action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_evaluate(None, response, now=60.0).action, SERVE_STALE)
        self.assertEqual(_evaluate(None, response, now=90.0).action, SERVE_STALE)
        self.assertEqual(_evaluate(None, response, now=91.0).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_requirements(self) -> None:
        self.assertEqual(
            _evaluate(None, "max-age=60, stale-while-revalidate=60, must-revalidate")
            .action,
            REVALIDATE,
        )
        self.assertEqual(
            _evaluate(None, "max-age=60, stale-while-revalidate=60, proxy-revalidate")
            .action,
            SERVE_STALE,
        )
        self.assertEqual(
            _evaluate(
                None,
                "max-age=60, stale-while-revalidate=60, proxy-revalidate",
                shared=True,
            ).action,
            REVALIDATE,
        )
        self.assertEqual(
            _evaluate("no-cache", "max-age=60, stale-while-revalidate=60").action,
            REVALIDATE,
        )

    def test_s_maxage_implies_proxy_revalidate_when_stale(self) -> None:
        response = "s-maxage=60, stale-while-revalidate=60"
        self.assertEqual(_evaluate(None, response, shared=True).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        decision = _evaluate(None, "max-age=60, stale-while-revalidate=-5", now=61.0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("no-cache", "MAX-AGE=10, stale-while-revalidate=5")
        self.assertEqual(_evaluate(*args), _evaluate(*args))


if __name__ == "__main__":
    unittest.main()
