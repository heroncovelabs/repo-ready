import unittest

from repo_ready.http_cache_validator_d27o9a_186 import (
    BYPASS,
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


def _evaluate(request: str | None, response: str | None, *, shared: bool, now: float):
    return evaluate(
        request,
        response,
        shared=shared,
        request_time=1000.0,
        response_time=1000.0,
        now=now,
        date=1000.0,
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_malformed_age_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_duplicate_age_directive_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds("99999999999"), 2**31)
        for bad in (None, "", "-1", "abc", "1e3", "١٢"):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_max_age_yields_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=400), 0)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_current_age_follows_rfc_algorithm(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=150, date=90, age="5"
        )
        # apparent 12, corrected age 5 + 2 = 7, initial 12, resident 48.
        self.assertEqual(age, 60)

    def test_current_age_ignores_invalid_age_header(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age="-3")
        self.assertEqual(age, 10)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = _evaluate(None, "max-age=60", shared=False, now=1030)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(_evaluate(None, "max-age=60", shared=False, now=1100).action, REVALIDATE)

    def test_s_maxage_override_changes_decision_by_cache_type(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(_evaluate(None, header, shared=True, now=1050).action, STORE_FRESH)
        self.assertEqual(_evaluate(None, header, shared=False, now=1050).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, no-cache, stale-while-revalidate=60"),
            ("no-store", "max-age=600, immutable"),
        ):
            for shared in (True, False):
                decision = _evaluate(request, response, shared=shared, now=1001)
                self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_evaluate(None, "private, max-age=60", shared=True, now=1001).action, BYPASS)
        self.assertEqual(
            _evaluate(None, "private, max-age=60", shared=False, now=1001).action, STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(_evaluate(None, "no-cache, max-age=60", shared=False, now=1001).action, REVALIDATE)
        self.assertEqual(_evaluate("no-cache", "max-age=60", shared=False, now=1001).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = _evaluate("no-cache", "max-age=60, immutable", shared=False, now=1001)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(_evaluate("max-age=5", "max-age=60", shared=False, now=1010).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_evaluate(None, header, shared=False, now=1080).action, SERVE_STALE)
        self.assertEqual(_evaluate(None, header, shared=True, now=1090).action, SERVE_STALE)
        self.assertEqual(_evaluate(None, header, shared=False, now=1091).action, REVALIDATE)

    def test_s_maxage_disables_stale_serving_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(_evaluate(None, header, shared=True, now=1080).action, REVALIDATE)

    def test_malformed_headers_revalidate_without_crashing(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=", "max-age", "s-maxage=x, max-age=9"):
            decision = _evaluate(None, header, shared=True, now=1001)
            self.assertEqual(decision.action, REVALIDATE, header)
            self.assertEqual(decision.freshness_lifetime, 0, header)

    def test_malformed_stale_while_revalidate_does_not_allow_stale(self) -> None:
        decision = _evaluate(None, "max-age=60, stale-while-revalidate=-30", shared=False, now=1070)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decision_is_deterministic_and_explained(self) -> None:
        request = parse_cache_control(None)
        response = parse_cache_control("max-age=60")
        first = decide(request, response, shared=False, lifetime=60, age=10)
        second = decide(request, response, shared=False, lifetime=60, age=10)
        self.assertEqual(first, second)
        self.assertEqual(first.reasons, ("response is fresh",))


if __name__ == "__main__":
    unittest.main()
