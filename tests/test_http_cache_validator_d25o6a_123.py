import unittest

from repo_ready.http_cache_validator_d25o6a_123 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    SHARED,
    PRIVATE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

T0 = 1_000_000


def fresh_decide(response_cc, cache_type=SHARED, *, request_cc=None, age_s=0, **kw):
    """Decision for a response stored at T0 and evaluated ``age_s`` seconds later."""
    return decide(
        request_cc,
        response_cc,
        cache_type=cache_type,
        response_time=T0,
        now=T0 + age_s,
        **kw,
    )


class ParseCacheControlTests(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("stale-while-revalidate=15")
        self.assertEqual(cc.stale_while_revalidate, 15)

    def test_flags_parsed(self):
        cc = parse_cache_control("no-cache, no-store, must-revalidate, immutable, private")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_parsed(self):
        self.assertTrue(parse_cache_control("public").public)

    def test_directive_names_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Store, IMMUTABLE, Private")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)

    def test_quoted_numeric_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_none_and_empty_header(self):
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))
        self.assertIsNone(parse_cache_control(None).max_age)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=3, bar")
        self.assertEqual(cc.max_age, 3)
        self.assertFalse(cc.malformed)

    def test_quoted_comma_does_not_split(self):
        cc = parse_cache_control('no-cache="Set-Cookie, Age", max-age=4')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 4)

    def test_value_above_cap_clamped(self):
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)

    def test_huge_digit_string_clamped_without_error(self):
        self.assertEqual(parse_cache_control("max-age=" + "9" * 5000).max_age, MAX_DELTA_SECONDS)

    def test_leading_zeros_do_not_inflate_value(self):
        self.assertEqual(parse_cache_control("max-age=0000000000060").max_age, 60)


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_negative_s_maxage_is_malformed(self):
        self.assertTrue(parse_cache_control('s-maxage="-5"').is_malformed("s-maxage"))

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("1.5", "abc", "10s", "0x10", "+5", " 5 ", '"5 "', '""'):
            with self.subTest(raw=raw):
                self.assertTrue(parse_cache_control(f"max-age={raw}").is_malformed("max-age"))

    def test_missing_value_is_malformed(self):
        self.assertTrue(parse_cache_control("max-age").is_malformed("max-age"))
        self.assertTrue(parse_cache_control("max-age=").is_malformed("max-age"))

    def test_unicode_digits_are_malformed(self):
        self.assertTrue(parse_cache_control("max-age=\u0661\u0662").is_malformed("max-age"))

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=1, max-age=2")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertIsNone(cc.max_age)

    def test_identical_duplicates_are_fine(self):
        cc = parse_cache_control("max-age=7, max-age=7")
        self.assertEqual(cc.max_age, 7)
        self.assertFalse(cc.is_malformed("max-age"))

    def test_malformed_header_does_not_crash_decide(self):
        d = fresh_decide("max-age=-1, s-maxage=abc, stale-while-revalidate=x=y")
        self.assertIn(d.action, (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS))

    def test_parse_age_rejects_negative_and_non_integer(self):
        for raw in ("-1", "1.0", "forty", ""):
            with self.subTest(raw=raw):
                self.assertEqual(parse_age(raw), (None, True))

    def test_parse_age_accepts_digits_and_caps(self):
        self.assertEqual(parse_age("12"), (12, False))
        self.assertEqual(parse_age("99999999999"), (MAX_DELTA_SECONDS, False))
        self.assertEqual(parse_age(None), (None, False))

    def test_malformed_age_header_forces_revalidate(self):
        d = fresh_decide("max-age=100", age_header="-3")
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_age_header_is_not_served_stale(self):
        d = fresh_decide("max-age=10, stale-while-revalidate=1000", age_s=50, age_header="x")
        self.assertEqual(d.action, REVALIDATE)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_max_age_used_when_no_s_maxage(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=60"), SHARED), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, SHARED), 300)

    def test_s_maxage_ignored_in_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, PRIVATE), 60)

    def test_malformed_s_maxage_in_shared_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, SHARED), 0)

    def test_malformed_s_maxage_ignored_in_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, PRIVATE), 60)

    def test_malformed_max_age_gives_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=x"), PRIVATE), 0)

    def test_unknown_cache_type_rejected(self):
        with self.assertRaises(ValueError):
            freshness_lifetime(parse_cache_control("max-age=1"), "proxy")


class CurrentAgeTests(unittest.TestCase):
    def test_resident_time_counts(self):
        self.assertEqual(current_age(age=None, date=None, response_time=T0, now=T0 + 25), 25)

    def test_age_header_counts(self):
        self.assertEqual(current_age(age=40, date=None, response_time=T0, now=T0 + 5), 45)

    def test_apparent_age_from_date(self):
        self.assertEqual(current_age(age=None, date=T0 - 30, response_time=T0, now=T0), 30)

    def test_larger_of_apparent_and_age_wins(self):
        self.assertEqual(current_age(age=10, date=T0 - 30, response_time=T0, now=T0), 30)

    def test_clock_skew_clamped_to_zero(self):
        self.assertEqual(current_age(age=None, date=T0 + 100, response_time=T0, now=T0 - 5), 0)


class DecisionTests(unittest.TestCase):
    def test_fresh_response_stored_fresh(self):
        d = fresh_decide("max-age=60", age_s=10)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_stale_response_revalidates(self):
        self.assertEqual(fresh_decide("max-age=60", age_s=60).action, REVALIDATE)

    def test_response_without_lifetime_is_stale(self):
        self.assertEqual(fresh_decide("public").action, REVALIDATE)

    def test_shared_cache_uses_s_maxage(self):
        # max-age=10 alone would be stale at age 20; s-maxage=100 keeps it fresh.
        d = fresh_decide("max-age=10, s-maxage=100", SHARED, age_s=20)
        self.assertEqual(d.action, STORE_FRESH)

    def test_private_cache_ignores_s_maxage(self):
        d = fresh_decide("max-age=10, s-maxage=100", PRIVATE, age_s=20)
        self.assertEqual(d.action, REVALIDATE)

    def test_shared_malformed_s_maxage_makes_response_stale(self):
        d = fresh_decide("max-age=100, s-maxage=-1", SHARED, age_s=1)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_private_malformed_s_maxage_uses_max_age(self):
        d = fresh_decide("max-age=100, s-maxage=-1", PRIVATE, age_s=1)
        self.assertEqual(d.action, STORE_FRESH)

    def test_no_store_response_bypasses(self):
        self.assertEqual(fresh_decide("no-store, max-age=100").action, BYPASS)

    def test_no_store_request_bypasses(self):
        d = fresh_decide("max-age=100", request_cc="no-store")
        self.assertEqual(d.action, BYPASS)

    def test_no_store_takes_precedence_over_stale_while_revalidate(self):
        d = fresh_decide("no-store, max-age=10, stale-while-revalidate=1000", age_s=50)
        self.assertEqual(d.action, BYPASS)

    def test_no_store_takes_precedence_over_fresh(self):
        d = fresh_decide("max-age=100, no-store", age_s=0, request_cc="max-age=100")
        self.assertEqual(d.action, BYPASS)

    def test_shared_cache_bypasses_private_response(self):
        self.assertEqual(fresh_decide("private, max-age=100", SHARED).action, BYPASS)

    def test_private_cache_stores_private_response(self):
        self.assertEqual(fresh_decide("private, max-age=100", PRIVATE).action, STORE_FRESH)

    def test_stale_while_revalidate_serves_stale_within_window(self):
        d = fresh_decide("max-age=10, stale-while-revalidate=30", age_s=35)
        self.assertEqual(d.action, SERVE_STALE)

    def test_stale_while_revalidate_window_boundary(self):
        self.assertEqual(fresh_decide("max-age=10, stale-while-revalidate=30", age_s=40).action, SERVE_STALE)
        self.assertEqual(fresh_decide("max-age=10, stale-while-revalidate=30", age_s=41).action, REVALIDATE)

    def test_stale_while_revalidate_expired_revalidates(self):
        d = fresh_decide("max-age=10, stale-while-revalidate=30", age_s=100)
        self.assertEqual(d.action, REVALIDATE)

    def test_must_revalidate_blocks_stale_while_revalidate(self):
        d = fresh_decide("max-age=10, stale-while-revalidate=30, must-revalidate", age_s=20)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_ignored(self):
        d = fresh_decide("max-age=10, stale-while-revalidate=-4", age_s=11)
        self.assertEqual(d.action, REVALIDATE)

    def test_request_no_cache_forces_revalidate(self):
        self.assertEqual(fresh_decide("max-age=100", request_cc="no-cache").action, REVALIDATE)

    def test_response_no_cache_forces_revalidate(self):
        self.assertEqual(fresh_decide("no-cache, max-age=100").action, REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self):
        d = fresh_decide("max-age=100", age_s=30, request_cc="max-age=10")
        self.assertEqual(d.action, REVALIDATE)

    def test_request_max_age_satisfied_stores_fresh(self):
        d = fresh_decide("max-age=100", age_s=5, request_cc="max-age=10")
        self.assertEqual(d.action, STORE_FRESH)

    def test_malformed_request_max_age_revalidates(self):
        self.assertEqual(fresh_decide("max-age=100", request_cc="max-age=-1").action, REVALIDATE)

    def test_immutable_does_not_change_fresh_action(self):
        self.assertEqual(fresh_decide("max-age=100, immutable").action, STORE_FRESH)

    def test_decision_is_deterministic(self):
        a = fresh_decide("max-age=10, stale-while-revalidate=30", age_s=35)
        b = fresh_decide("max-age=10, stale-while-revalidate=30", age_s=35)
        self.assertEqual(a, b)

    def test_unknown_cache_type_rejected(self):
        with self.assertRaises(ValueError):
            fresh_decide("max-age=1", cache_type="gateway")


if __name__ == "__main__":
    unittest.main()
