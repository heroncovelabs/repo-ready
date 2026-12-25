import unittest

from repo_ready.http_cache_validator_d25o2_199 import (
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

NO_REQUEST = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_request_directives(self) -> None:
        cc = parse_cache_control("max-age=5, min-fresh=3, max-stale")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.min_fresh, 3)
        self.assertEqual(cc.max_stale, MAX_DELTA_SECONDS)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", "+5", "١"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_recorded_without_crashing(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=abc, stale-while-revalidate=2.5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_argument_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_malformed_max_age_treated_as_stale(self) -> None:
        response = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False), REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,max-age="unterminated, ===, no-store')
        self.assertIsInstance(cc, CacheControl)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(NO_REQUEST, response, age=300, shared=True), STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=300, shared=False), REVALIDATE)

    def test_expires_fallback(self) -> None:
        response = CacheControl()
        self.assertEqual(
            freshness_lifetime(response, shared=False, date=1000, expires=1300), 300
        )
        self.assertEqual(
            freshness_lifetime(response, shared=False, date=1000, expires=900), 0
        )
        self.assertEqual(freshness_lifetime(response, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_and_delays(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date=1001, age_value=5
        )
        # corrected_initial_age = max(1, 5 + 2) = 7; resident_time = 8
        self.assertEqual(age, 15)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date=900)
        self.assertEqual(age, 100)

    def test_clock_skew_never_negative_apparent_age(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1004, date=2000)
        self.assertEqual(age, 4)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=59, shared=False), STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=60, shared=False), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, s-maxage=600, stale-while-revalidate=60, no-cache"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(NO_REQUEST, response, age=0, shared=shared), BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("No-Store")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, age=0, shared=False), BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True), BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False), STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False), REVALIDATE)
        request = parse_cache_control("no-cache")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, fresh, age=0, shared=False), REVALIDATE)

    def test_immutable_skips_request_no_cache_while_fresh(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(request, response, age=10, shared=False), STORE_FRESH)
        self.assertEqual(decide(request, response, age=700, shared=False), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, age=30, shared=False), STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=75, shared=False), SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=90, shared=False), REVALIDATE)

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=False), REVALIDATE)

    def test_proxy_revalidate_applies_to_shared_caches_only(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=True), REVALIDATE)
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=False), SERVE_STALE)

    def test_request_max_age_and_min_fresh(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=10")
        self.assertEqual(decide(request, response, age=20, shared=False), REVALIDATE)
        request = parse_cache_control("min-fresh=100")
        self.assertEqual(decide(request, response, age=550, shared=False), REVALIDATE)
        self.assertEqual(decide(request, response, age=400, shared=False), STORE_FRESH)

    def test_request_max_stale(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-stale=20")
        self.assertEqual(decide(request, response, age=75, shared=False), SERVE_STALE)
        self.assertEqual(decide(request, response, age=90, shared=False), REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        results = {decide(NO_REQUEST, response, age=70, shared=True) for _ in range(5)}
        self.assertEqual(results, {SERVE_STALE})


if __name__ == "__main__":
    unittest.main()
