import unittest

from repo_ready.http_cache_validator_d24a6_080 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


def decide(response: str, *, shared: bool, age: float, request: str = "", **kwargs):
    return decide_cache_action(
        parse_cache_control(request),
        parse_cache_control(response),
        shared=shared,
        age=age,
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

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30", foo=bar')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.invalid, frozenset())

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "١"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))

    def test_conflicting_duplicates_are_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)
        cc = parse_cache_control("max-age=5, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.invalid)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("2.5"))
        self.assertIsNone(parse_age(None))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=999), 10)

    def test_malformed_governing_directive_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=999), 0)
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(now=1100, request_time=995, response_time=1000, date=990, age=3)
        # apparent 10, corrected age value 3 + 5 = 8, resident 100.
        self.assertEqual(age, 110)

    def test_defaults_and_clock_skew(self) -> None:
        self.assertEqual(current_age(now=1010, request_time=1000, response_time=1000), 10)
        self.assertEqual(
            current_age(now=1000, request_time=1000, response_time=1000, date=2000), 0
        )


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        result = decide("max-age=60", shared=False, age=30)
        self.assertEqual(result.action, STORE_FRESH)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(decide(response, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(response, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("max-age=600, no-store, immutable, stale-while-revalidate=60", ""),
            ("max-age=600, public", "no-store"),
            ("NO-STORE, no-cache", ""),
        ):
            with self.subTest(response=response, request=request):
                result = decide(response, shared=False, age=0, request=request)
                self.assertEqual(result.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_authorized_request_requires_public_in_shared_cache(self) -> None:
        self.assertEqual(
            decide("max-age=60", shared=True, age=0, has_authorization=True).action, BYPASS
        )
        self.assertEqual(
            decide("public, max-age=60", shared=True, age=0, has_authorization=True).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide("max-age=60", shared=False, age=0, has_authorization=True).action,
            STORE_FRESH,
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(response, shared=False, age=75).action, SERVE_STALE)
        self.assertEqual(decide(response, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(response, shared=True, age=110).action, SERVE_STALE)
        self.assertEqual(decide(response, shared=False, age=110).action, REVALIDATE)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(
            decide("max-age=60", shared=False, age=0, request="No-Cache").action, REVALIDATE
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(
            decide("max-age=60", shared=False, age=20, request="max-age=10").action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=60", shared=False, age=5, request="max-age=10").action, STORE_FRESH
        )

    def test_immutable_fresh_response_skips_request_revalidation(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(
            decide(response, shared=False, age=10, request="no-cache").action, STORE_FRESH
        )
        self.assertEqual(
            decide(response, shared=False, age=700, request="no-cache").action, REVALIDATE
        )

    def test_malformed_headers_never_crash(self) -> None:
        cases = {
            "max-age=-60": REVALIDATE,
            "max-age=abc, stale-while-revalidate=30": REVALIDATE,
            "max-age=60, stale-while-revalidate=1.5": REVALIDATE,
            '=, ,,max-age="", "unterminated': REVALIDATE,
        }
        for response, expected in cases.items():
            with self.subTest(response=response):
                self.assertEqual(decide(response, shared=False, age=61).action, expected)

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(
            decide("max-age=60", shared=False, age=0, request="max-age=-1").action, REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", shared=True, age=70)
        second = decide("max-age=60, stale-while-revalidate=30", shared=True, age=70)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
