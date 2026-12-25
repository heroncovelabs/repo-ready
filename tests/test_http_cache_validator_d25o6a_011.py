import unittest

from repo_ready.http_cache_validator_d25o6a_011 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, Foo"')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_max_stale_without_value_allows_any_staleness(self) -> None:
        cc = parse_cache_control("max-stale")
        self.assertTrue(cc.max_stale_any)
        self.assertIsNone(cc.max_stale)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", " ", "1e3", "+3", '"-1"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, stale-while-revalidate")
        self.assertEqual(cc.invalid, ("max-age", "stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide(None, "max-age=-1", shared=False, age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_max_age_ignores_expires_fallback(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires_delta=300), 0)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide(
            None, "max-age=10, stale-while-revalidate=1.5", shared=False, age=11
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(parse_age_header("-3"), 0)
        self.assertEqual(parse_age_header("abc"), 0)
        self.assertEqual(parse_age_header(None), 0)
        self.assertEqual(parse_age_header("42, 7"), 42)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_drives_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(None, header, shared=True, age=300).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=300).action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_copy_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_delta=120), 120)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_delta=-5), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            age_value=10,
            date_value=1000,
            request_time=1000,
            response_time=1002,
            now=1030,
        )
        # corrected_initial_age = max(2, 10 + 2) = 12; resident time = 28.
        self.assertEqual(age, 40)

    def test_apparent_age_wins_over_age_header(self) -> None:
        age = current_age(
            age_value=0, date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(
            age_value=0, date_value=2000, request_time=1000, response_time=1000, now=990
        )
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.age, 30)

    def test_immutable_fresh_response(self) -> None:
        decision = decide(None, "max-age=60, immutable", shared=True, age=59)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_no_store_takes_precedence(self) -> None:
        cases = [
            (None, "no-store, max-age=600, stale-while-revalidate=60, public"),
            (None, "no-cache, no-store"),
            ("no-store", "max-age=600"),
            ("No-Store, max-stale", "max-age=600, immutable"),
        ]
        for request, response in cases:
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = decide(request, response, shared=shared, age=0)
                    self.assertEqual(decision.action, BYPASS)
                    self.assertEqual(decision.reason, "no-store")

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(None, header, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(None, header, shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(
            decide(None, "no-cache, max-age=60", shared=False, age=0).action, REVALIDATE
        )
        self.assertEqual(
            decide("no-cache", "max-age=60", shared=False, age=0).action, REVALIDATE
        )

    def test_request_max_age_exceeded(self) -> None:
        decision = decide("max-age=10", "max-age=60", shared=False, age=20)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=True, age=89).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=90).action, REVALIDATE)

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(None, header, shared=False, age=70).action, REVALIDATE)

    def test_s_maxage_blocks_stale_serving_in_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=True, age=70).action, REVALIDATE)
        self.assertEqual(decide(None, header, shared=False, age=70).action, SERVE_STALE)

    def test_request_max_stale(self) -> None:
        self.assertEqual(
            decide("max-stale=20", "max-age=60", shared=False, age=80).action,
            SERVE_STALE,
        )
        self.assertEqual(
            decide("max-stale=20", "max-age=60", shared=False, age=81).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-stale", "max-age=60", shared=False, age=10**6).action,
            SERVE_STALE,
        )

    def test_accepts_parsed_directives(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(CacheControl(), response, shared=True, age=1)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_deterministic(self) -> None:
        args = ("max-stale=5", "max-age=10, stale-while-revalidate=3")
        first = decide(*args, shared=True, age=12)
        self.assertEqual(first, decide(*args, shared=True, age=12))


if __name__ == "__main__":
    unittest.main()
