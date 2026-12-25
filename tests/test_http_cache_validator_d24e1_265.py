import unittest

from repo_ready.http_cache_validator_d24e1_265 import (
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

    def test_quoted_values_and_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, must-understand"), CacheControl())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 7 "), 7)
        for bad in (None, "", "-3", "+3", "1e3", "2.0", '"x"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_stale(self) -> None:
        response = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(CacheControl(), response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_duplicate_does_not_override_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=-5").max_age, 5)

    def test_malformed_s_maxage_is_stale_for_shared_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=oops")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=10, shared=False).action, STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(CacheControl(), response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(CacheControl(), response, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1100,
            date_value=990,
            age_value=5,
        )
        # apparent 12, corrected age 7 -> initial 12, plus 98 resident.
        self.assertEqual(age, 110)

    def test_defaults_and_clock_skew(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=10, now=40), 30)
        self.assertEqual(
            current_age(request_time=10, response_time=10, now=10, date_value=50),
            0,
        )


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("max-age=60, no-cache, no-store, stale-while-revalidate=30")
        for shared in (True, False):
            self.assertEqual(decide(CacheControl(), response, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        fresh = parse_cache_control("max-age=60")
        self.assertEqual(
            decide(CacheControl(), parse_cache_control("no-cache, max-age=60"), age=0, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(parse_cache_control("no-cache"), fresh, age=0, shared=False).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(CacheControl(), response, age=59, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(CacheControl(), response, age=60, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=89, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=90, shared=True).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, no-cache")
        self.assertEqual(decide(CacheControl(), response, age=70, shared=False).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        request = parse_cache_control("max-age=0")
        self.assertEqual(
            decide(request, parse_cache_control("max-age=60"), age=5, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(request, parse_cache_control("max-age=60, immutable"), age=5, shared=False).action,
            STORE_FRESH,
        )


if __name__ == "__main__":
    unittest.main()
