import unittest

from repo_ready.http_cache_validator_d25o6a_159 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1000.0  # response time, request time, date all anchored here


def decide(response, *, shared=True, request=None, now=None, age_header=None, date=T0):
    return evaluate_cache(
        request_cache_control=request,
        response_cache_control=response,
        shared=shared,
        response_time=T0,
        request_time=T0,
        now=T0 if now is None else now,
        date=date,
        age_header=age_header,
    )


class ParseDirectivesTests(unittest.TestCase):
    def test_max_age_parsed(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertFalse(cc.max_age_malformed)

    def test_s_maxage_parsed_and_marked_present(self):
        cc = parse_cache_control("s-maxage=120")
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.s_maxage_present)
        self.assertFalse(cc.s_maxage_malformed)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-Age=5, S-MAXAGE=7, No-Cache, NO-STORE, Must-Revalidate")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)

    def test_no_cache_and_no_store_parsed(self):
        cc = parse_cache_control("no-cache, no-store")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertFalse(cc.stale_while_revalidate_malformed)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_private_and_public_parsed(self):
        self.assertTrue(parse_cache_control("private").private)
        self.assertFalse(parse_cache_control("private").public)
        self.assertTrue(parse_cache_control("PUBLIC").public)
        self.assertFalse(parse_cache_control("PUBLIC").private)

    def test_quoted_delta_value_is_accepted(self):
        cc = parse_cache_control('max-age="90"')
        self.assertEqual(cc.max_age, 90)
        self.assertFalse(cc.max_age_malformed)

    def test_quoted_field_list_does_not_split_on_inner_comma(self):
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age=4')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 4)

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_absent_header_gives_defaults(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertFalse(cc.s_maxage_present)

    def test_unknown_directives_are_ignored(self):
        cc = parse_cache_control("x-custom=1, max-age=3, mystery")
        self.assertEqual(cc.max_age, 3)

    def test_empty_elements_are_ignored(self):
        cc = parse_cache_control(" , max-age=3 ,, ")
        self.assertEqual(cc.max_age, 3)

    def test_clamp_to_2_pow_31(self):
        cc = parse_cache_control(f"max-age={2**31 + 1}")
        self.assertEqual(cc.max_age, 2**31)
        self.assertFalse(cc.max_age_malformed)

    def test_value_exactly_2_pow_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_huge_value_clamped_without_overflow_error(self):
        self.assertEqual(parse_delta_seconds("9" * 5000), MAX_DELTA_SECONDS)


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.max_age_malformed)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("1.5", "abc", "+5", "1e3", "0x10", "5 6", '""', "", "\u0665"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertTrue(cc.max_age_malformed)
                self.assertIsNone(cc.max_age)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertTrue(cc.max_age_malformed)
        cc = parse_cache_control("max-age=")
        self.assertTrue(cc.max_age_malformed)

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertTrue(cc.max_age_malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_duplicates_are_accepted(self):
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertFalse(cc.max_age_malformed)

    def test_malformed_s_maxage_flagged(self):
        cc = parse_cache_control("s-maxage=-3")
        self.assertTrue(cc.s_maxage_malformed)
        self.assertIsNone(cc.s_maxage)

    def test_malformed_stale_while_revalidate_flagged(self):
        cc = parse_cache_control("stale-while-revalidate=soon")
        self.assertTrue(cc.stale_while_revalidate_malformed)
        self.assertIsNone(cc.stale_while_revalidate)

    def test_malformed_age_header_does_not_crash_and_is_stale(self):
        d = decide("max-age=100", age_header="-5", now=T0 + 1)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertGreaterEqual(d.current_age, MAX_DELTA_SECONDS)

    def test_parse_delta_seconds_rejects_malformed_without_raising(self):
        for raw in (None, "", "-1", "1.0", "x", '"-2"'):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_parse_delta_seconds_accepts_quoted_digits(self):
        self.assertEqual(parse_delta_seconds('"42"'), 42)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_private_cache_uses_max_age(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_cache_uses_max_age_without_s_maxage(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_missing_directives_give_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_zero_s_maxage_overrides_max_age(self):
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_max_age_gives_zero(self):
        cc = parse_cache_control("max-age=-9")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_resident_time_counts(self):
        age = current_age(response_time=T0, request_time=T0, now=T0 + 30, date=T0)
        self.assertEqual(age, 30)

    def test_age_header_is_added(self):
        age = current_age(response_time=T0, request_time=T0, now=T0, date=T0, age_header="45")
        self.assertEqual(age, 45)

    def test_apparent_age_from_date_skew(self):
        age = current_age(response_time=T0, request_time=T0, now=T0, date=T0 - 20)
        self.assertEqual(age, 20)

    def test_missing_date_and_age_gives_resident_only(self):
        age = current_age(response_time=T0, request_time=T0, now=T0 + 5, date=None)
        self.assertEqual(age, 5)

    def test_negative_resident_time_clamped(self):
        age = current_age(response_time=T0, request_time=T0, now=T0 - 10, date=T0)
        self.assertEqual(age, 0)

    def test_age_header_clamped_to_limit(self):
        age = current_age(
            response_time=T0, request_time=T0, now=T0, date=T0, age_header=str(10**12)
        )
        self.assertEqual(age, MAX_DELTA_SECONDS)


class DecisionTests(unittest.TestCase):
    def test_fresh_shared_response_is_store_fresh(self):
        d = decide("max-age=60", now=T0 + 10)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_expired_response_must_revalidate(self):
        self.assertEqual(decide("max-age=60", now=T0 + 60).action, ACTION_REVALIDATE)

    def test_no_directives_always_revalidate(self):
        self.assertEqual(decide(None, now=T0).action, ACTION_REVALIDATE)

    def test_private_response_bypasses_shared_cache(self):
        d = decide("max-age=60, private", shared=True, now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_response_is_stored_by_private_cache(self):
        d = decide("max-age=60, private", shared=False, now=T0)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_public_response_is_stored_by_shared_cache(self):
        self.assertEqual(decide("max-age=60, public", shared=True).action, ACTION_STORE_FRESH)

    def test_request_no_cache_forces_revalidation(self):
        d = decide("max-age=60", request="no-cache", now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_response_no_cache_forces_revalidation_even_when_fresh(self):
        d = decide("max-age=60, no-cache", now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_limits_freshness(self):
        self.assertEqual(
            decide("max-age=60", request="max-age=5", now=T0 + 10).action, ACTION_REVALIDATE
        )
        self.assertEqual(
            decide("max-age=60", request="max-age=20", now=T0 + 10).action, ACTION_STORE_FRESH
        )

    def test_malformed_request_max_age_forces_revalidation(self):
        self.assertEqual(
            decide("max-age=60", request="max-age=x", now=T0).action, ACTION_REVALIDATE
        )


class SMaxAgeOverrideTests(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_when_max_age_expired(self):
        d = decide("max-age=10, s-maxage=300", shared=True, now=T0 + 100)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 300)

    def test_private_cache_ignores_s_maxage_and_revalidates(self):
        d = decide("max-age=10, s-maxage=300", shared=False, now=T0 + 100)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 10)

    def test_s_maxage_zero_makes_shared_response_stale(self):
        d = decide("max-age=300, s-maxage=0", shared=True, now=T0 + 1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache_no_fallback(self):
        d = decide("max-age=300, s-maxage=-1", shared=True, now=T0 + 1)
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_with_stale_while_revalidate_is_not_served_fresh(self):
        d = decide(
            "max-age=300, s-maxage=bad, stale-while-revalidate=60", shared=True, now=T0 + 1
        )
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertNotEqual(d.action, ACTION_STORE_FRESH)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        d = decide("max-age=300, s-maxage=bad", shared=False, now=T0 + 1)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 300)


class NoStorePrecedenceTests(unittest.TestCase):
    def test_response_no_store_beats_max_age(self):
        d = decide("max-age=600, no-store", shared=False, now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_response_no_store_beats_s_maxage(self):
        d = decide("s-maxage=600, no-store", shared=True, now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_response_no_store_beats_stale_while_revalidate(self):
        d = decide("max-age=1, stale-while-revalidate=600, no-store", now=T0 + 5)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_response(self):
        d = decide("max-age=600", request="no-store", now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self):
        d = decide("no-cache, no-store", now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)


class StaleWhileRevalidateTests(unittest.TestCase):
    def test_stale_within_window_is_served_stale(self):
        d = decide("max-age=10, stale-while-revalidate=30", now=T0 + 20)
        self.assertEqual(d.action, ACTION_SERVE_STALE)
        self.assertEqual(d.current_age, 20)

    def test_stale_at_window_edge_must_revalidate(self):
        d = decide("max-age=10, stale-while-revalidate=30", now=T0 + 40)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_stale_beyond_window_must_revalidate(self):
        d = decide("max-age=10, stale-while-revalidate=30", now=T0 + 100)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_serving_stale(self):
        d = decide("max-age=10, stale-while-revalidate=30, must-revalidate", now=T0 + 20)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_no_swr_directive_means_no_stale_serving(self):
        self.assertEqual(decide("max-age=10", now=T0 + 11).action, ACTION_REVALIDATE)

    def test_malformed_swr_does_not_allow_stale_serving(self):
        d = decide("max-age=10, stale-while-revalidate=-5", now=T0 + 11)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_swr_applies_to_shared_s_maxage_lifetime(self):
        d = decide("max-age=10, s-maxage=50, stale-while-revalidate=20", shared=True, now=T0 + 60)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_swr_window_measured_from_freshness_end(self):
        # Age 15 with lifetime 10 is 5s past expiry; a 30s window covers it.
        d = decide("max-age=10, stale-while-revalidate=30", now=T0 + 15)
        self.assertEqual(d.action, ACTION_SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
