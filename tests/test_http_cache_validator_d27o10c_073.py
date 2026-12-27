import unittest

from repo_ready.http_cache_validator_d27o10c_073 import (
    BYPASS,
    DELTA_SECONDS_MAX,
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
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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

    def test_quoted_arguments_and_unknown_directives(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age="45", foo=bar')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, DELTA_SECONDS_MAX)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age", "max-age=", "max-age=١٢"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 30 "), 30)
        self.assertIsNone(parse_delta_seconds("+30"))
        self.assertIsNone(parse_delta_seconds("-30"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=-5, public")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_REQUEST, response, shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_only_matters_to_shared_caches(self) -> None:
        response = parse_cache_control("s-maxage=x, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=0).action, REVALIDATE)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=-3")
        self.assertIsNone(response.stale_while_revalidate)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=11).action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=120).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        response = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(response, shared=True, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(response, shared=True, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(response, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=1000, response_time=1002, now=1010, date=995, age_header="3")
        # apparent_age = 7, corrected_age_value = 3 + 2 = 5, resident_time = 8
        self.assertEqual(age, 15)

    def test_invalid_age_header_is_ignored(self) -> None:
        for header in ("-4", "abc", "2.5"):
            with self.subTest(header=header):
                age = current_age(request_time=1000, response_time=1000, now=1010, age_header=header)
                self.assertEqual(age, 10)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, s-maxage=600, immutable, public")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(NO_REQUEST, response, shared=shared, age=0).action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, shared=False, age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        cases = {59: STORE_FRESH, 60: SERVE_STALE, 89: SERVE_STALE, 90: REVALIDATE}
        for age, action in cases.items():
            with self.subTest(age=age):
                decision = decide(NO_REQUEST, response, shared=False, age=age)
                self.assertEqual(decision.action, action)
                self.assertEqual(decision.freshness_lifetime, 60)
                self.assertEqual(decision.current_age, age)

    def test_request_directives(self) -> None:
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(parse_cache_control("no-cache"), response, shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide(parse_cache_control("max-age=5"), response, shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide(parse_cache_control("max-age=50"), response, shared=False, age=10).action, STORE_FRESH)

    def test_immutable_fresh_response_skips_request_no_cache(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request, response, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide(request, response, shared=False, age=601).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, shared=True, age=70)
        second = decide(NO_REQUEST, response, shared=True, age=70)
        self.assertEqual(first, second)
        self.assertEqual(first.reasons, ("stale response within stale-while-revalidate window",))


if __name__ == "__main__":
    unittest.main()
