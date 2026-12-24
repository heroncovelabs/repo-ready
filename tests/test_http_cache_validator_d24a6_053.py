import unittest

from repo_ready.http_cache_validator_d24a6_053 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_supported_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, No-Store, S-MaxAge=5, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie", x-ext=1')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.errors, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", '"-1"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.is_malformed("max-age"))

    def test_missing_argument_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.errors), 2)

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age=5 junk, "unterminated, =, public')
        self.assertTrue(cc.public)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-1, stale-while-revalidate=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, 0, shared=False).action, SERVE_STALE)
        self.assertEqual(
            decide(parse_cache_control("max-age=1.5"), 0, shared=False).action,
            REVALIDATE,
        )

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_request_max_age_revalidates(self) -> None:
        request = parse_cache_control("max-age=-3")
        response = parse_cache_control("max-age=60")
        decision = decide(response, 1, shared=False, request=request)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(cc, 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, 120, shared=False).action, REVALIDATE)

    def test_falls_back_to_expires(self) -> None:
        cc = CacheControl()
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=1000, expires=1300), 300
        )
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=10), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_uses_corrected_initial_age_plus_resident_time(self) -> None:
        age = current_age(
            date_value=100, request_time=100, response_time=102, now=110, age_value=5
        )
        self.assertEqual(age, 15)

    def test_apparent_age_wins_when_larger(self) -> None:
        age = current_age(date_value=50, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 50)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(date_value=200, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 0)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            current_age(
                date_value=0, request_time=0, response_time=0, now=0, age_value=-1
            )
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=5, response_time=1, now=10)


class DecideTest(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, stale-while-revalidate=60, immutable, no-cache"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, 0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        decision = decide(response, 0, shared=False, request=request)
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, 0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, 0, shared=False).action, STORE_FRESH)

    def test_no_cache_revalidates_even_when_fresh(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(response, 0, shared=False).action, REVALIDATE)

    def test_fresh_then_stale(self) -> None:
        response = parse_cache_control("public, max-age=60")
        fresh = decide(response, 59, shared=True)
        self.assertEqual(fresh.action, STORE_FRESH)
        self.assertEqual(fresh.freshness_lifetime, 60)
        self.assertEqual(fresh.current_age, 59)
        self.assertEqual(decide(response, 60, shared=True).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, 30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, 60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, 89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, 90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = parse_cache_control(
            "max-age=10, s-maxage=100, stale-while-revalidate=20"
        )
        self.assertEqual(decide(response, 110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(response, 110, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_accepted_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(
            decide(response, 31, shared=False, request=request).action, REVALIDATE
        )
        self.assertEqual(
            decide(response, 30, shared=False, request=request).action, STORE_FRESH
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        immutable = parse_cache_control("max-age=600, immutable")
        plain = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(immutable, 10, shared=False, request=request).action, STORE_FRESH
        )
        self.assertEqual(
            decide(plain, 10, shared=False, request=request).action, REVALIDATE
        )
        self.assertEqual(
            decide(immutable, 700, shared=False, request=request).action, REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(response, 75, shared=True)
        self.assertEqual(first, decide(response, 75, shared=True))


if __name__ == "__main__":
    unittest.main()
