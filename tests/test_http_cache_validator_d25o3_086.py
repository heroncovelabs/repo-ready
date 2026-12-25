import unittest

from repo_ready.http_cache_validator_d25o3_086 import (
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


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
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
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_quoted_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, must-understand, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_huge_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTest(unittest.TestCase):
    def test_malformed_age_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", "+5", '"-3"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_age_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_first_occurrence_is_not_overridden(self) -> None:
        cc = parse_cache_control("max-age=-1, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_garbage_headers_do_not_crash(self) -> None:
        for header in ('"', '=,=,=', 'max-age="unterminated', "\x00;;", "=5"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"0"'), 0)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-0"))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-5", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed response directive: max-age", decision.reasons)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=60", "max-age=abc", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("malformed request directive: max-age", decision.reasons)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_caches_ignore_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(
            freshness_lifetime(parse_cache_control("s-maxage=600"), shared=False), 0
        )

    def test_valid_s_maxage_survives_malformed_max_age(self) -> None:
        cc = parse_cache_control("max-age=oops, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent_age = 2, corrected_age_value = 10 + 1, resident_time = 30
        age = current_age(
            date=1000, request_time=1001, response_time=1002, now=1032, age=10
        )
        self.assertEqual(age, 41)

    def test_apparent_age_dominates_when_larger(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", shared=False, age=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.is_fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 59))

    def test_stale_response_revalidates(self) -> None:
        decision = decide("max-age=60", shared=False, age=60)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, no-cache, stale-while-revalidate=60, immutable"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, shared=shared, age=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", "No-Store", shared=False, age=0)
        self.assertEqual(decision.action, BYPASS)

    def test_private_response_in_shared_cache_bypasses(self) -> None:
        header = "private, max-age=600"
        self.assertEqual(decide(header, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(header, shared=False, age=0).action, STORE_FRESH)

    def test_public_response_is_cacheable_in_shared_cache(self) -> None:
        self.assertEqual(
            decide("public, max-age=60", shared=True, age=0).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide("no-cache, max-age=600", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        decision = decide("max-age=600", "no-cache", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        fresh = decide(header, "no-cache", shared=False, age=10)
        stale = decide(header, "no-cache", shared=False, age=600)
        self.assertEqual(fresh.action, STORE_FRESH)
        self.assertEqual(stale.action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        too_old = decide("max-age=600", "max-age=30", shared=False, age=31)
        at_limit = decide("max-age=600", "max-age=30", shared=False, age=30)
        self.assertEqual(too_old.action, REVALIDATE)
        self.assertEqual(at_limit.action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, shared=True, age=110).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=110).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        decision = decide("max-age=60, stale-while-revalidate=-1", shared=False, age=61)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIn(
            "malformed response directive: stale-while-revalidate", decision.reasons
        )

    def test_no_cache_beats_stale_while_revalidate(self) -> None:
        header = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, age=70).action, REVALIDATE)

    def test_negative_age_is_clamped(self) -> None:
        decision = decide("max-age=60", shared=False, age=-5)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=bad, s-maxage=5, stale-while-revalidate=9",)
        first = decide(*args, shared=True, age=7)
        self.assertEqual(first, decide(*args, shared=True, age=7))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
