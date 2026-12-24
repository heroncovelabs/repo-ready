import unittest

from repo_ready.http_cache_validator_m23_a05 import (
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
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_response_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "Public, MAX-AGE=60, S-MaxAge=120, Stale-While-Revalidate=30, "
            "IMMUTABLE, No-Cache, NO-STORE, Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)
        self.assertFalse(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_request_directives(self) -> None:
        cc = parse_cache_control("max-age=0, min-fresh=10, max-stale")
        self.assertEqual(cc.max_age, 0)
        self.assertEqual(cc.min_fresh, 10)
        self.assertEqual(cc.max_stale, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-stale=5").max_stale, 5)

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('max-age="60", private="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, , max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.invalid, ())

    def test_malformed_values_are_reported_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, min-fresh"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIsNone(cc.min_fresh)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate", "min-fresh")
        )

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(
            parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS
        )


class ParseDeltaSecondsTest(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(" 7 "), 7)
        self.assertEqual(parse_delta_seconds(3), 3)

    def test_malformed(self) -> None:
        for value in ("-5", "1.0", "", "+3", "1e3", "٣", -1, 2.0, True, None, "\"\""):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_missing_or_invalid_freshness_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_invalid_s_maxage_falls_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            date=1000, request_time=1002, response_time=1005, now=1100, age_header="10"
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 95.
        self.assertEqual(age, 108)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-3", "abc", "1.5"):
            with self.subTest(header=header):
                age = current_age(
                    date=1000,
                    request_time=1000,
                    response_time=1000,
                    now=1020,
                    age_header=header,
                )
                self.assertEqual(age, 20)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=120, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(cc, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            parse_cache_control("No-Store"),
            age=0,
            shared=False,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_response(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)
        decision = decide(
            parse_cache_control("max-age=600"),
            parse_cache_control("no-cache"),
            age=0,
            shared=False,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=75, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=91, shared=False).action, REVALIDATE)
        self.assertEqual(decide(cc, age=75, shared=True).action, SERVE_STALE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(cc, age=75, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_s_maxage_in_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=60, max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=75, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, age=75, shared=False).action, SERVE_STALE)

    def test_proxy_revalidate_only_applies_to_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(cc, age=75, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, age=75, shared=False).action, SERVE_STALE)

    def test_request_max_stale(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-stale=20")
        self.assertEqual(decide(response, request, age=70, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, request, age=81, shared=False).action, REVALIDATE)

    def test_request_max_age_and_min_fresh(self) -> None:
        response = parse_cache_control("max-age=600")
        too_old = parse_cache_control("max-age=30")
        self.assertEqual(decide(response, too_old, age=60, shared=False).action, REVALIDATE)
        not_fresh_enough = parse_cache_control("min-fresh=100")
        decision = decide(response, not_fresh_enough, age=550, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(
            decide(response, not_fresh_enough, age=10, shared=False).action, STORE_FRESH
        )

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(response, request, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, request, age=600, shared=False).action, REVALIDATE)

    def test_malformed_headers_never_crash(self) -> None:
        for header in (
            "max-age=-60",
            "max-age=sixty",
            "max-age=",
            "max-age=1.5, s-maxage=-2",
            'max-age="unterminated',
            "=,,=, ;;",
        ):
            with self.subTest(header=header):
                decision = decide(parse_cache_control(header), age=0, shared=True)
                self.assertEqual(decision.action, REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_request_directive_is_ignored(self) -> None:
        decision = decide(
            parse_cache_control("max-age=60"),
            parse_cache_control("max-age=-1"),
            age=10,
            shared=False,
        )
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
