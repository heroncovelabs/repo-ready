import unittest

from repo_ready.http_cache_validator_d24a6_041 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000


def decide(response, request=None, *, shared=False, elapsed=0, **kwargs):
    return decide_cache_action(
        response, request, shared=shared, response_time=T0, now=T0 + elapsed, **kwargs
    )


class ParseCacheControlTest(unittest.TestCase):
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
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

    def test_whitespace_and_empty_elements(self) -> None:
        cc = parse_cache_control(" ,max-age = 10 ,, public ,")
        self.assertEqual(cc, CacheControl(max_age=10, public=True))

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('max-age="5", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc, CacheControl(max_age=5, no_cache=True, private=True))

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_huge_value_is_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_garbage_tokens_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age 5, ="x", "unterminated, public')
        self.assertTrue(cc.public)
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age 5", '="x"', '"unterminated'))

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-60")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 600), 0)
        self.assertEqual(decide("max-age=-60").action, REVALIDATE)

    def test_malformed_max_age_does_not_hide_valid_one(self) -> None:
        cc = parse_cache_control("max-age=x, max-age=30")
        self.assertEqual(freshness_lifetime(cc, shared=False), 30)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in (None, "", "-3", "4.0", "1e3", "+7", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 90), 90)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 - 90), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time(self) -> None:
        self.assertEqual(current_age(response_time=T0, now=T0 + 25), 25)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(
            request_time=T0 - 2, response_time=T0, now=T0 + 10, date=T0 - 1, age="30"
        )
        self.assertEqual(age, 30 + 2 + 10)

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(current_age(response_time=T0, now=T0, date=T0 - 50), 50)

    def test_malformed_age_header_ignored(self) -> None:
        self.assertEqual(current_age(response_time=T0, now=T0 + 5, age="-10"), 5)
        self.assertEqual(current_age(response_time=T0, now=T0 + 5, age="soon"), 5)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        result = decide("max-age=60", elapsed=10)
        self.assertEqual(result.action, STORE_FRESH)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", elapsed=60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "max-age=600, immutable, stale-while-revalidate=60, public, no-store"
        self.assertEqual(decide(response).action, BYPASS)
        self.assertEqual(decide("max-age=600", "no-store").action, BYPASS)
        self.assertEqual(decide("no-cache, NO-STORE", shared=True).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_s_maxage_override_decides_freshness(self) -> None:
        shared = decide("max-age=10, s-maxage=100", shared=True, elapsed=50)
        private = decide("max-age=10, s-maxage=100", shared=False, elapsed=50)
        self.assertEqual((shared.action, shared.freshness_lifetime), (STORE_FRESH, 100))
        self.assertEqual((private.action, private.freshness_lifetime), (REVALIDATE, 10))

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide("max-age=60, no-cache").action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("max-age=60", "no-cache").action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-age=5", elapsed=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-age=20", elapsed=10).action, STORE_FRESH)

    def test_malformed_request_max_age_ignored(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=-5", elapsed=10).action, STORE_FRESH)

    def test_immutable_fresh_ignores_request_revalidation(self) -> None:
        self.assertEqual(decide("max-age=60, immutable", "no-cache").action, STORE_FRESH)
        self.assertEqual(
            decide("max-age=60, immutable", "no-cache", elapsed=61).action, REVALIDATE
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, elapsed=59).action, STORE_FRESH)
        self.assertEqual(decide(response, elapsed=60).action, SERVE_STALE)
        self.assertEqual(decide(response, elapsed=90).action, SERVE_STALE)
        self.assertEqual(decide(response, elapsed=91).action, REVALIDATE)

    def test_stale_while_revalidate_not_used_with_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, no-cache"
        self.assertEqual(decide(response, elapsed=70).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_ignored(self) -> None:
        response = "max-age=60, stale-while-revalidate=-30"
        self.assertEqual(decide(response, elapsed=70).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        first = decide("s-maxage=30, max-age=5", shared=True, elapsed=7, age="3")
        second = decide("s-maxage=30, max-age=5", shared=True, elapsed=7, age="3")
        self.assertEqual(first, second)
        self.assertEqual(first.current_age, 10)


if __name__ == "__main__":
    unittest.main()
