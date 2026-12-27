import unittest

from repo_ready.http_cache_validator_d27o9a_147 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_directive_names_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MAXAGE=30, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        self.assertEqual(
            parse_cache_control("max-age=10, stale-while-revalidate=5").stale_while_revalidate, 5
        )

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)

    def test_private_and_public_parsed(self) -> None:
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertFalse(parse_cache_control("PRIVATE").public)
        self.assertTrue(parse_cache_control("public").public)
        self.assertFalse(parse_cache_control("public").private)

    def test_private_with_field_list_is_private(self) -> None:
        self.assertTrue(parse_cache_control('private="Set-Cookie, X-Foo"').private)

    def test_no_cache_with_field_list_is_no_cache(self) -> None:
        self.assertTrue(parse_cache_control('no-cache="Set-Cookie"').no_cache)

    def test_quoted_comma_does_not_split_directive(self) -> None:
        cc = parse_cache_control('private="a,max-age=5", max-age=100')
        self.assertEqual(cc.max_age, 100)
        self.assertFalse(cc.malformed)

    def test_empty_and_none_header(self) -> None:
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control("").malformed, frozenset())
        self.assertEqual(parse_cache_control("  ,  ").malformed, frozenset())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=abc, max-age=7")
        self.assertEqual(cc.max_age, 7)
        self.assertFalse(cc.malformed)


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("123"), 123)

    def test_quoted_digits_accepted(self) -> None:
        self.assertEqual(parse_delta_seconds('"42"'), 42)

    def test_clamped_above_2_31(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("99999999999999999999999"), 2**31)

    def test_exactly_2_31_not_changed(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_huge_digit_string_does_not_crash(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 5000), 2**31)

    def test_clamp_applies_in_header(self) -> None:
        self.assertEqual(parse_cache_control("max-age=4294967296").max_age, 2**31)

    def test_missing_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(""))
        self.assertIsNone(parse_delta_seconds('""'))

    def test_negative_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))

    def test_non_digit_is_malformed(self) -> None:
        for bad in ["abc", "1.5", "+3", "1e3", "0x10", "12 34", "٣"]:
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class TestMalformedHeaders(unittest.TestCase):
    def test_max_age_without_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_non_integer_s_maxage_is_malformed(self) -> None:
        cc = parse_cache_control('s-maxage="ten"')
        self.assertIn("s-maxage", cc.malformed)

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_max_age_does_not_crash_decide(self) -> None:
        d = decide(None, "max-age=abc", now=10, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertFalse(cc.malformed)

    def test_malformed_age_header_is_stale_not_crash(self) -> None:
        self.assertEqual(current_age("-3", response_time=0, now=0), 2**31)
        self.assertEqual(current_age("junk", response_time=0, now=0), 2**31)
        d = decide(None, "max-age=100", age_header="-3", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_valid_age_header_counted(self) -> None:
        self.assertEqual(current_age("30", response_time=100, now=105), 35)

    def test_age_header_clamped(self) -> None:
        self.assertEqual(current_age(str(2**40), response_time=0, now=0), 2**31)

    def test_now_before_response_time_not_negative(self) -> None:
        self.assertEqual(current_age(None, response_time=100, now=50), 0)


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_in_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_used_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_no_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_in_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_s_maxage_clamped(self) -> None:
        cc = parse_cache_control("s-maxage=99999999999")
        self.assertEqual(freshness_lifetime(cc, shared=True), 2**31)

    def test_malformed_s_maxage_in_shared_makes_decision_stale(self) -> None:
        d = decide(None, "max-age=60, s-maxage=oops", now=10, response_time=0, shared=True)
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_private_cache_is_fresh(self) -> None:
        d = decide(None, "max-age=60, s-maxage=oops", now=10, response_time=0, shared=False)
        self.assertEqual(d.action, ACTION_STORE_FRESH)


class TestDecisions(unittest.TestCase):
    def test_store_fresh(self) -> None:
        d = decide(None, "max-age=60", age_header="10", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.current_age, 10)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_fresh_boundary_is_stale(self) -> None:
        d = decide(None, "max-age=60", age_header="60", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_revalidate_when_stale(self) -> None:
        d = decide(None, "max-age=60", now=100, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.current_age, 100)

    def test_s_maxage_override_in_decision(self) -> None:
        resp = "max-age=10, s-maxage=1000"
        self.assertEqual(
            decide(None, resp, now=500, response_time=0, shared=True).action, ACTION_STORE_FRESH
        )
        self.assertEqual(
            decide(None, resp, now=500, response_time=0, shared=False).action, ACTION_REVALIDATE
        )

    def test_no_store_response_bypasses(self) -> None:
        d = decide(None, "max-age=60, no-store", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_precedence_over_fresh_and_no_cache(self) -> None:
        d = decide(None, "max-age=600, no-cache, no-store", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        d = decide(None, "max-age=1, stale-while-revalidate=100, no-store", now=5, response_time=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        d = decide("no-store", "max-age=600", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_precedence_over_s_maxage(self) -> None:
        d = decide(None, "s-maxage=600, no-store", now=0, response_time=0, shared=True)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_applies_in_private_cache(self) -> None:
        d = decide(None, "max-age=600, no-store", now=0, response_time=0, shared=False)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_response_bypasses_shared_cache(self) -> None:
        d = decide(None, "max-age=600, private", now=0, response_time=0, shared=True)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_response_fresh_in_private_cache(self) -> None:
        d = decide(None, "max-age=600, private", now=0, response_time=0, shared=False)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_request_no_cache_revalidates(self) -> None:
        d = decide("no-cache", "max-age=600", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        d = decide(None, "max-age=600, no-cache", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_limits_age(self) -> None:
        self.assertEqual(
            decide("max-age=5", "max-age=600", now=10, response_time=0).action, ACTION_REVALIDATE
        )
        self.assertEqual(
            decide("max-age=50", "max-age=600", now=10, response_time=0).action, ACTION_STORE_FRESH
        )

    def test_malformed_request_max_age_revalidates(self) -> None:
        d = decide("max-age=x", "max-age=600", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_immutable_does_not_change_decision(self) -> None:
        d = decide(None, "max-age=600, immutable", now=0, response_time=0)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=0", "max-age=10, stale-while-revalidate=5")
        self.assertEqual(
            decide(args[0], args[1], now=12, response_time=0),
            decide(args[0], args[1], now=12, response_time=0),
        )


class TestStaleWhileRevalidate(unittest.TestCase):
    RESP = "max-age=10, stale-while-revalidate=30"

    def test_serve_stale_inside_window(self) -> None:
        d = decide(None, self.RESP, now=20, response_time=0)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_serve_stale_at_window_start(self) -> None:
        # age 10 equals lifetime: stale, with 0 seconds into the window.
        d = decide(None, self.RESP, now=10, response_time=0)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_revalidate_at_and_after_window_end(self) -> None:
        # age 40 - lifetime 10 == 30 == swr: window closed.
        d = decide(None, self.RESP, now=40, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_zero_swr_never_serves_stale(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=0", now=11, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_swr_ignored_when_fresh(self) -> None:
        d = decide(None, self.RESP, now=5, response_time=0)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_swr_uses_shared_lifetime(self) -> None:
        resp = "max-age=10, s-maxage=100, stale-while-revalidate=30"
        self.assertEqual(
            decide(None, resp, now=50, response_time=0, shared=True).action, ACTION_STORE_FRESH
        )
        self.assertEqual(
            decide(None, resp, now=50, response_time=0, shared=False).action, ACTION_REVALIDATE
        )

    def test_malformed_swr_treated_as_zero(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=-1", now=11, response_time=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_swr_clamped_large_value(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=99999999999999", now=10**9, response_time=0)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_swr_with_resident_time_and_age_header(self) -> None:
        d = decide(
            None, self.RESP, age_header="5", response_time=100, now=115, shared=True
        )
        # age = 5 + 15 = 20, stale by 10, within the 30s window.
        self.assertEqual(d.current_age, 20)
        self.assertEqual(d.action, ACTION_SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
