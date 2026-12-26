import unittest

from repo_ready.http_cache_validator_d26o7a_159 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    DELTA_SECONDS_MAX,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=120")
        self.assertEqual(cc.stale_while_revalidate, 120)

    def test_no_cache_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=3600, immutable").immutable)

    def test_public_and_private_parsed(self) -> None:
        self.assertTrue(parse_cache_control("public").public)
        self.assertFalse(parse_cache_control("public").private)
        self.assertTrue(parse_cache_control("private").private)
        self.assertFalse(parse_cache_control("private").public)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, NO-Cache, No-Store, PUBLIC, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)

    def test_stale_while_revalidate_name_case_insensitive(self) -> None:
        cc = parse_cache_control("STALE-While-Revalidate=5")
        self.assertEqual(cc.stale_while_revalidate, 5)

    def test_multiple_header_values_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_quoted_comma_list_does_not_split(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=7')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 7)

    def test_empty_and_none_headers(self) -> None:
        for value in (None, "", " , "):
            cc = parse_cache_control(value)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)
            self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directives_recorded_not_fatal(self) -> None:
        cc = parse_cache_control("x-custom, max-age=4")
        self.assertIn("x-custom", cc.unknown)
        self.assertEqual(cc.max_age, 4)


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("86400"), 86400)

    def test_quoted_digits_accepted(self) -> None:
        self.assertEqual(parse_delta_seconds('"42"'), 42)

    def test_overflow_clamped_to_2_pow_31(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), DELTA_SECONDS_MAX)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_negative_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds('"-1"'))

    def test_non_integer_is_malformed(self) -> None:
        for value in ("1.5", "+3", "1e3", "abc", "", '""', " ", "0x10", "1 2", None):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_private_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_only_private_cache_gets_zero(self) -> None:
        cc = parse_cache_control("s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directives_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_malformed_max_age_gives_zero(self) -> None:
        cc = parse_cache_control("max-age=soon")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_counts(self) -> None:
        self.assertEqual(current_age(now=1100, response_time=1000), 100)

    def test_age_header_added(self) -> None:
        self.assertEqual(
            current_age(now=1010, response_time=1000, age="50"), 60
        )

    def test_apparent_age_from_date_wins_when_larger(self) -> None:
        # Date is 200s before response arrived: apparent age 200 > Age 50.
        self.assertEqual(
            current_age(now=1000, response_time=1000, date=800, age="50"), 200
        )

    def test_clock_skew_clamped(self) -> None:
        self.assertEqual(current_age(now=900, response_time=1000, date=1100), 0)

    def test_malformed_age_does_not_crash_and_is_stale(self) -> None:
        for bad in ("-3", "x", "1.0", ""):
            with self.subTest(age=bad):
                value = current_age(now=1000, response_time=1000, age=bad)
                self.assertEqual(value, 2**31)

    def test_age_header_above_limit_clamped(self) -> None:
        self.assertEqual(
            current_age(now=1000, response_time=1000, age=str(2**40)), 2**31
        )


class TestDecideSharedVsPrivate(unittest.TestCase):
    def test_fresh_response_stored(self) -> None:
        d = decide(None, "max-age=60", shared=True, age=10)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_stale_without_swr_revalidates(self) -> None:
        d = decide(None, "max-age=60", shared=False, age=60)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_s_maxage_makes_shared_cache_stale_earlier(self) -> None:
        resp = "max-age=100, s-maxage=10"
        self.assertEqual(decide(None, resp, shared=True, age=20).action, ACTION_REVALIDATE)
        self.assertEqual(decide(None, resp, shared=False, age=20).action, ACTION_STORE_FRESH)

    def test_private_response_bypassed_by_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0).action, ACTION_BYPASS)
        self.assertEqual(decide(None, "private, max-age=60", shared=False, age=0).action, ACTION_STORE_FRESH)

    def test_request_no_cache_forces_revalidation(self) -> None:
        d = decide("no-cache", "max-age=60", shared=False, age=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_response_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        d = decide(None, "no-cache, max-age=60", shared=False, age=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=60", shared=False, age=10).action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=50", "max-age=60", shared=False, age=10).action, ACTION_STORE_FRESH)

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(decide("max-age=-1", "max-age=60", shared=False, age=1).action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=100, must-revalidate", shared=False, age=20)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_proxy_revalidate_blocks_serve_stale_only_in_shared_cache(self) -> None:
        resp = "max-age=10, stale-while-revalidate=100, proxy-revalidate"
        self.assertEqual(decide(None, resp, shared=True, age=20).action, ACTION_REVALIDATE)
        self.assertEqual(decide(None, resp, shared=False, age=20).action, ACTION_SERVE_STALE)

    def test_decision_reports_age_and_lifetime(self) -> None:
        d = decide(None, "max-age=30", shared=True, age=7)
        self.assertEqual((d.current_age, d.freshness_lifetime), (7, 30))


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_within_window_serves_stale(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=25)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_window_boundary_is_inclusive(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=40)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_past_window_revalidates(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=41)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_fresh_response_not_served_as_stale(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=5)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_malformed_swr_grants_no_window(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=abc", shared=False, age=12)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_swr_applies_after_malformed_s_maxage_in_shared_cache(self) -> None:
        # Malformed s-maxage counts as stale; the window still bounds serving.
        d = decide(None, "max-age=100, s-maxage=-1, stale-while-revalidate=5", shared=True, age=3)
        self.assertEqual(d.action, ACTION_SERVE_STALE)
        d = decide(None, "max-age=100, s-maxage=-1, stale-while-revalidate=5", shared=True, age=6)
        self.assertEqual(d.action, ACTION_REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_fresh_response(self) -> None:
        d = decide(None, "no-store, max-age=600", shared=False, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_response_no_store_beats_stale_while_revalidate(self) -> None:
        d = decide(None, "no-store, max-age=10, stale-while-revalidate=100", shared=False, age=20)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_request_no_store_bypasses_fresh_response(self) -> None:
        d = decide("no-store", "max-age=600", shared=True, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        d = decide("no-cache", "no-store", shared=False, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_bypasses_even_with_malformed_max_age(self) -> None:
        d = decide(None, "no-store, max-age=bad", shared=True, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_stale_and_recorded(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertEqual(decide(None, "max-age=-10", shared=False, age=0).action, ACTION_REVALIDATE)

    def test_non_integer_s_maxage_recorded_as_malformed(self) -> None:
        cc = parse_cache_control("s-maxage=1.5")
        self.assertIsNone(cc.s_maxage)
        self.assertTrue(cc.is_malformed("s-maxage"))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertTrue(cc.is_malformed("max-age"))
        cc = parse_cache_control("max-age=")
        self.assertTrue(cc.is_malformed("max-age"))

    def test_quoted_valid_value_is_not_malformed(self) -> None:
        cc = parse_cache_control('max-age="15"')
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_invalid_value_is_malformed(self) -> None:
        self.assertTrue(parse_cache_control('max-age="-2"').is_malformed("max-age"))

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_agreeing_duplicate_max_age_is_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_overflow_max_age_clamped(self) -> None:
        cc = parse_cache_control("max-age=5000000000")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(freshness_lifetime(cc, shared=False), 2**31)

    def test_garbage_header_does_not_crash(self) -> None:
        for header in ("=====", ",,,,", '"unterminated, max-age=3', "max-age=1=2"):
            with self.subTest(header=header):
                decide(header, header, shared=True, age=0)

    def test_malformed_age_header_makes_response_stale(self) -> None:
        age = current_age(now=1000, response_time=1000, age="-4")
        self.assertEqual(decide(None, "max-age=60", shared=False, age=age).action, ACTION_REVALIDATE)


if __name__ == "__main__":
    unittest.main()
