import unittest

from repo_ready.http_cache_validator_d25o3_159 import (
    MAX_DELTA_SECONDS,
    CacheAction,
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
        self.assertEqual(parse_cache_control("  ,  , "), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_malformed_age_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_age_directive_without_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").malformed, ("max-age",))

    def test_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("99999999999"), MAX_DELTA_SECONDS)
        for bad in (None, "", "-5", "+5", "1e3", "3.0", "١٢", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_cache_falls_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_malformed_lifetime_is_stale(self) -> None:
        self.assertEqual(
            freshness_lifetime(parse_cache_control("max-age=-10"), shared=False), 0
        )
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1010,
            date_value=995,
            age_header="3",
        )
        # apparent_age=7, corrected_age_value=3+2=5, resident_time=8
        self.assertEqual(age, 15)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(
            request_time=1000, response_time=1001, now=1001, date_value=1001, age_header="100"
        )
        self.assertEqual(age, 101)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-4", "abc", "1.5", None):
            age = current_age(
                request_time=1000, response_time=1000, now=1020, age_header=header
            )
            self.assertEqual(age, 20, header)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=990, date_value=2000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60", age=60, shared=False).action, CacheAction.REVALIDATE
        )

    def test_s_maxage_override(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, response, age=50, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(None, response, age=50, shared=False).action, CacheAction.REVALIDATE)

    def test_no_store_precedence(self) -> None:
        cases = [
            (None, "no-store, max-age=600, immutable, stale-while-revalidate=60"),
            ("no-store", "max-age=600, public"),
            ("max-age=600", "No-Store, no-cache"),
        ]
        for request, response in cases:
            for shared in (True, False):
                decision = decide(request, response, age=0, shared=shared)
                self.assertEqual(decision.action, CacheAction.BYPASS, (request, response))

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", age=0, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", age=0, shared=False).action, CacheAction.STORE_FRESH
        )

    def test_public_is_cacheable_in_shared_cache(self) -> None:
        self.assertEqual(decide(None, "public, max-age=60", age=0, shared=True).action, CacheAction.STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        decision = decide(None, "no-cache, max-age=600, immutable", age=0, shared=False)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=60", age=0, shared=False).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=5", "max-age=60", age=10, shared=False).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=20", "max-age=60", age=10, shared=False).action, CacheAction.STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(decide("max-age=-1", "max-age=60", age=10, shared=False).action, CacheAction.STORE_FRESH)

    def test_immutable_skips_request_revalidation_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", response, age=10, shared=False).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide("max-age=0", response, age=10, shared=False).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(None, response, age=600, shared=False).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=59, shared=False).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(None, response, age=75, shared=False).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(None, response, age=90, shared=False).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(None, response, age=91, shared=False).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_does_not_override_request_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("no-cache", response, age=70, shared=False).action, CacheAction.REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        for response in ("max-age=-60", "max-age=abc", "max-age", "max-age=1.5", "=,,=", '"unterminated'):
            decision = decide(None, response, age=0, shared=False)
            self.assertEqual(decision.action, CacheAction.REVALIDATE, response)
            self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide(None, "max-age=60, stale-while-revalidate=-5", age=61, shared=False)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, s-maxage=30, stale-while-revalidate=10")
        first = decide(*args, age=35, shared=True)
        self.assertEqual(first, decide(*args, age=35, shared=True))
        self.assertEqual(first.action, CacheAction.REVALIDATE)


if __name__ == "__main__":
    unittest.main()
