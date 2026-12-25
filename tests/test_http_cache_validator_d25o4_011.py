import unittest

from repo_ready.http_cache_validator_d25o4_011 import (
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


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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

    def test_empty_and_none_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_malformed_age_directives_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, no-cache"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").invalid, ("max-age", "s-maxage"))

    def test_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("99999999999"), DELTA_SECONDS_MAX)
        for bad in (None, "", "-1", "+1", "1e3", "١٢", " 1 2 "):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=500), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_directive_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        cc = parse_cache_control("s-maxage=x, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(date=1000, request_time=1001, response_time=1003, now=1010, age="5")
        # corrected_initial_age = max(3, 5 + 2) = 7; resident_time = 7
        self.assertEqual(age, 14)

    def test_apparent_age_dominates(self) -> None:
        self.assertEqual(current_age(date=900, request_time=1000, response_time=1000, now=1000), 100)

    def test_malformed_age_header_ignored(self) -> None:
        for bad in ("-3", "abc", "1.5"):
            self.assertEqual(
                current_age(date=1000, request_time=1000, response_time=1000, now=1004, age=bad),
                4,
            )

    def test_rejects_non_numeric_times(self) -> None:
        with self.assertRaises(TypeError):
            current_age(date="x", request_time=0, response_time=0, now=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            current_age(date=float("nan"), request_time=0, response_time=0, now=0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_shared_vs_private(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        self.assertEqual(decide(header, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide("max-age=600", "NO-STORE", age=0, shared=True).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "no-cache", age=0, shared=False).action, REVALIDATE)

    def test_immutable_fresh_skips_request_no_cache(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(decide(header, "no-cache", age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=61, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=30", age=40, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", age=20, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=91, shared=False).action, REVALIDATE)

    def test_malformed_headers_revalidate_without_crashing(self) -> None:
        for header in ("max-age=-1", "max-age=abc", "max-age=1.5", "max-age", "=,=,"):
            self.assertEqual(decide(header, age=0, shared=False).action, REVALIDATE, header)
        decision = decide("max-age=60, stale-while-revalidate=-5", age=70, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "s-maxage=30, max-age=10, stale-while-revalidate=5"
        results = {decide(header, age=33, shared=True) for _ in range(5)}
        self.assertEqual(len(results), 1)
        self.assertEqual(results.pop().action, SERVE_STALE)

    def test_rejects_invalid_age(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)
        with self.assertRaises(TypeError):
            decide("max-age=60", age="5", shared=False)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
