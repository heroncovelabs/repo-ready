import unittest

from repo_ready.http_cache_validator_m23_d05 import (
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


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.errors, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "MAX-AGE=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Token", no-store')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_store)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, community=UCI"), CacheControl())

    def test_rejects_non_string_lines(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control([b"max-age=1"])  # type: ignore[list-item]


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age", "max-age=", "max-age=+5", "max-age=٣"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))
                self.assertEqual(len(cc.errors), 1)

    def test_malformed_directive_does_not_hide_others(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, max-age=10, public")
        self.assertEqual(cc.max_age, 10)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires_delta=300), 0)
        self.assertEqual(decide_cache_action(cc, age=0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_makes_response_stale_only_for_shared_caches(self) -> None:
        cc = parse_cache_control("s-maxage=abc, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=-30")
        self.assertEqual(decide_cache_action(cc, age=15, shared=False).action, REVALIDATE)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-1"))
        self.assertIsNone(parse_age("4.2"))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide_cache_action(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(cc, age=120, shared=False).action, REVALIDATE)

    def test_falls_back_to_expires_then_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires_delta=90), 90)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires_delta=-5), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_and_response_delay(self) -> None:
        self.assertEqual(current_age(now=1100, request_time=998, response_time=1000), 102)

    def test_age_header_and_date_take_the_larger_correction(self) -> None:
        self.assertEqual(current_age(now=1010, request_time=1000, response_time=1000, age=30), 40)
        self.assertEqual(current_age(now=1010, request_time=1000, response_time=1000, date=950, age=30), 60)

    def test_future_date_is_clamped(self) -> None:
        self.assertEqual(current_age(now=1000, request_time=1000, response_time=1000, date=2000), 0)

    def test_rejects_inconsistent_times(self) -> None:
        with self.assertRaises(ValueError):
            current_age(now=900, request_time=1000, response_time=1000)
        with self.assertRaises(ValueError):
            current_age(now=float("nan"), request_time=1000, response_time=1000)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))
        self.assertTrue(decision.fresh)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.fresh)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        response = parse_cache_control("no-store, max-age=600, s-maxage=600, stale-while-revalidate=60, immutable")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide_cache_action(response, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        self.assertEqual(decide_cache_action(response, age=0, shared=False, request=request).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide_cache_action(response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide_cache_action(response, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide_cache_action(response, age=0, shared=False).action, REVALIDATE)
        request = parse_cache_control("No-Cache")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide_cache_action(fresh, age=0, shared=False, request=request).action, REVALIDATE)

    def test_request_max_age_is_honoured_unless_immutable(self) -> None:
        request = parse_cache_control("max-age=0")
        mutable = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide_cache_action(mutable, age=5, shared=False, request=request).action, REVALIDATE)
        self.assertEqual(decide_cache_action(immutable, age=5, shared=False, request=request).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(response, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(response, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        must = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide_cache_action(must, age=70, shared=False).action, REVALIDATE)
        proxy = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide_cache_action(proxy, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide_cache_action(proxy, age=70, shared=False).action, SERVE_STALE)
        s_maxage = parse_cache_control("s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(s_maxage, age=70, shared=True).action, REVALIDATE)

    def test_rejects_invalid_age(self) -> None:
        for age in (-1, 1.5, True):
            with self.subTest(age=age), self.assertRaises(ValueError):
                decide_cache_action(CacheControl(), age=age, shared=False)  # type: ignore[arg-type]

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide_cache_action(response, age=70, shared=True),
            decide_cache_action(response, age=70, shared=True),
        )


if __name__ == "__main__":
    unittest.main()
