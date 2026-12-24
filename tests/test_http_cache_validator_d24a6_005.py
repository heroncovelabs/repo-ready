import unittest

from repo_ready.http_cache_validator_d24a6_005 import (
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
    parse_delta_seconds,
)


def _decide(request: str | None, response: str | None, *, shared: bool, elapsed: float):
    return decide(
        request,
        response,
        shared=shared,
        request_time=1000.0,
        response_time=1000.0,
        now=1000.0 + elapsed,
        date=1000.0,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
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

    def test_quoted_values_and_qualified_no_cache(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, X-Id"')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=500")
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_values_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_or_empty_values_are_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "42" '), 42)
        for bad in (None, "", "-5", "+5", "1e3", "3.0", "٣", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = _decide(None, "max-age=-60", shared=False, elapsed=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed max-age", decision.reasons[0])

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back(self) -> None:
        response = "s-maxage=soon, max-age=600"
        self.assertEqual(_decide(None, response, shared=True, elapsed=5).action, REVALIDATE)
        self.assertEqual(_decide(None, response, shared=False, elapsed=5).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = _decide(None, "max-age=10, stale-while-revalidate=x", shared=False, elapsed=15)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = _decide("max-age=-1", "max-age=60", shared=False, elapsed=10)
        self.assertEqual(decision.action, STORE_FRESH)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=200, expires=100), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_follows_rfc_calculation(self) -> None:
        # apparent_age = 10, corrected_age_value = 5 + 2, resident_time = 30
        age = current_age(request_time=108, response_time=110, now=140, date=100, age=5)
        self.assertEqual(age, 40)
        age = current_age(request_time=100, response_time=102, now=110, date=None, age=20)
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = _decide(None, "max-age=60", shared=False, elapsed=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))
        self.assertTrue(decision.is_fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = "max-age=60, s-maxage=300"
        self.assertEqual(_decide(None, response, shared=True, elapsed=120).action, STORE_FRESH)
        self.assertEqual(_decide(None, response, shared=False, elapsed=120).action, REVALIDATE)

    def test_s_maxage_forbids_serving_stale_in_shared_cache(self) -> None:
        response = "s-maxage=60, max-age=60, stale-while-revalidate=120"
        self.assertEqual(_decide(None, response, shared=True, elapsed=90).action, REVALIDATE)
        self.assertEqual(_decide(None, response, shared=False, elapsed=90).action, SERVE_STALE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, immutable"),
            ("no-store", "max-age=600"),
            ("no-cache", "NO-STORE, no-cache, stale-while-revalidate=60"),
            (None, "no-store, max-age=-1"),
        ):
            for shared in (True, False):
                decision = _decide(request, response, shared=shared, elapsed=1)
                self.assertEqual(decision.action, BYPASS, (request, response, shared))

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_decide(None, "private, max-age=60", shared=True, elapsed=1).action, BYPASS)
        self.assertEqual(_decide(None, "private, max-age=60", shared=False, elapsed=1).action, STORE_FRESH)
        self.assertEqual(_decide(None, "public, max-age=60", shared=True, elapsed=1).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(_decide(None, "no-cache, max-age=60", shared=False, elapsed=1).action, REVALIDATE)
        self.assertEqual(_decide("no-cache", "max-age=60", shared=True, elapsed=1).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        response = "max-age=60, immutable"
        self.assertEqual(_decide("no-cache", response, shared=False, elapsed=10).action, STORE_FRESH)
        self.assertEqual(_decide("no-cache", response, shared=False, elapsed=90).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        decision = _decide("max-age=10", "max-age=60", shared=False, elapsed=20)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_decide(None, response, shared=True, elapsed=60).action, SERVE_STALE)
        self.assertEqual(_decide(None, response, shared=True, elapsed=90).action, SERVE_STALE)
        self.assertEqual(_decide(None, response, shared=True, elapsed=91).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(_decide(None, "max-age=60", shared=False, elapsed=61).action, REVALIDATE)
        self.assertEqual(_decide(None, None, shared=False, elapsed=0).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("no-cache", "max-age=60, s-maxage=30")
        first = _decide(*args, shared=True, elapsed=10)
        self.assertEqual(first, _decide(*args, shared=True, elapsed=10))


if __name__ == "__main__":
    unittest.main()
