import unittest

from repo_ready.http_cache_validator_d26o8b_023 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30, "
            "NO-CACHE, No-Store, IMMUTABLE, Private, PUBLIC"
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="300", no-cache="Set-Cookie, X-Foo", public')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99, must-understand, foo=bar")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+5", "１０", "10s"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3, public")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.public)

    def test_malformed_first_occurrence_is_not_rescued(self) -> None:
        cc = parse_cache_control("max-age=-1, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide(None, "max-age=abc", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_makes_response_stale_for_shared_cache(self) -> None:
        self.assertEqual(decide(None, "s-maxage=1.5, max-age=60", shared=True, age=5).action, REVALIDATE)
        self.assertEqual(decide(None, "s-maxage=1.5, max-age=60", shared=False, age=5).action, STORE_FRESH)

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="60, no-store')
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(parse_age("-5"), 0)
        self.assertEqual(parse_age("1.5"), 0)
        self.assertEqual(parse_age("42, 7"), 42)
        self.assertEqual(parse_age(None), 0)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1100.0, date=1000.0), 100)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=900.0, date=1000.0), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=2000.0, date=1000.0), 5)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        age = current_age(request_time=1000.0, response_time=1002.0, now=1030.0, date=995.0, age="3")
        # apparent_age 7, corrected_age_value 3 + 2 = 5 -> initial 7, resident 28.
        self.assertEqual(age, 35)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=1000.0, response_time=1001.0, now=1011.0, age="100")
        self.assertEqual(age, 111)

    def test_clock_skew_and_malformed_age_are_safe(self) -> None:
        age = current_age(request_time=1000.0, response_time=1000.0, now=1010.0, date=2000.0, age="oops")
        self.assertEqual(age, 10)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_in_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, s-maxage=600, stale-while-revalidate=60, immutable, public, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(None, header, shared=shared, age=0).action, BYPASS)
        self.assertEqual(decide("NO-STORE", "max-age=600", shared=False, age=0).action, BYPASS)
        self.assertEqual(decide(None, "no-cache, NO-STORE", shared=False, age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(None, "private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=600", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide("no-cache", "max-age=600, immutable", shared=False, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, no-cache"
        self.assertEqual(decide(None, header, shared=False, age=70).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(decide("max-age=0", "max-age=600", shared=False, age=5).action, REVALIDATE)
        self.assertEqual(decide("max-age=0", "max-age=600, immutable", shared=False, age=5).action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=5")
        first = decide(*args, shared=True, age=62)
        self.assertEqual(first, decide(*args, shared=True, age=62))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
