import unittest

from repo_ready.http_cache_validator_d25o6a_135 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def decide(response, *, shared=True, age=0, request=None):
    return decide_cache_action(
        request_cache_control=request,
        response_cache_control=response,
        shared=shared,
        current_age=age,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self):
        self.assertEqual(parse_cache_control("stale-while-revalidate=15").stale_while_revalidate, 15)

    def test_no_cache_no_store_parsed(self):
        cc = parse_cache_control("no-cache, no-store")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=10, immutable").immutable)

    def test_private_and_public_parsed(self):
        self.assertTrue(parse_cache_control("private").private)
        self.assertTrue(parse_cache_control("public").public)

    def test_directive_names_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MAXAGE=7, No-Store, PRIVATE, Stale-While-Revalidate=3")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertEqual(cc.stale_while_revalidate, 3)

    def test_quoted_delta_seconds_accepted(self):
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_empty_and_none_header(self):
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control("").max_age, None)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=9, zzz")
        self.assertEqual(cc.max_age, 9)
        self.assertFalse(cc.max_age_malformed)

    def test_huge_value_clamped_to_2_pow_31(self):
        self.assertEqual(parse_delta_seconds(str(2**40)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control(f"max-age={2**31 + 1}").max_age, 2**31)

    def test_value_exactly_2_pow_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)


class TestFreshnessAndActions(unittest.TestCase):
    def test_shared_s_maxage_overrides_max_age(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=10, s-maxage=100"), shared=True), 100)

    def test_private_cache_ignores_s_maxage(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=10, s-maxage=100"), shared=False), 10)

    def test_private_cache_ignores_malformed_s_maxage(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=10, s-maxage=-1"), shared=False), 10)

    def test_shared_store_fresh_when_age_below_lifetime(self):
        d = decide("s-maxage=60", shared=True, age=59)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_shared_revalidate_when_stale(self):
        self.assertEqual(decide("max-age=60", shared=True, age=60).action, ACTION_REVALIDATE)

    def test_private_cache_uses_max_age_not_s_maxage(self):
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=False, age=50).action, ACTION_REVALIDATE)

    def test_shared_private_response_bypassed(self):
        self.assertEqual(decide("private, max-age=60", shared=True).action, ACTION_BYPASS)

    def test_private_cache_stores_private_response(self):
        self.assertEqual(decide("private, max-age=60", shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_request_no_cache_forces_revalidate(self):
        self.assertEqual(decide("max-age=60", age=0, request="no-cache").action, ACTION_REVALIDATE)

    def test_response_no_cache_forces_revalidate(self):
        self.assertEqual(decide("no-cache, max-age=60", age=0).action, ACTION_REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self):
        self.assertEqual(decide("max-age=60", age=10, request="max-age=5").action, ACTION_REVALIDATE)

    def test_no_explicit_lifetime_revalidates(self):
        self.assertEqual(decide("public", age=0).action, ACTION_REVALIDATE)

    def test_decision_is_deterministic(self):
        a = decide("max-age=60", age=30)
        b = decide("max-age=60", age=30)
        self.assertEqual(a, b)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_used(self):
        age = compute_current_age(age_header="30", date=None, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 30)

    def test_resident_time_added(self):
        age = compute_current_age(age_header=None, date=None, request_time=0, response_time=0, now=12)
        self.assertEqual(age, 12)

    def test_negative_clock_skew_clamped(self):
        age = compute_current_age(age_header=None, date=500, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 0)

    def test_response_delay_counted(self):
        age = compute_current_age(age_header=None, date=None, request_time=0, response_time=100, now=100)
        self.assertEqual(age, 100)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_serve_stale_within_window(self):
        d = decide("max-age=60, stale-while-revalidate=30", age=70)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_serve_stale_boundary_inclusive(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=90).action, ACTION_SERVE_STALE)

    def test_revalidate_after_window(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=91).action, ACTION_REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, must-revalidate", age=70).action,
            ACTION_REVALIDATE,
        )

    def test_no_cache_disables_stale_serving(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30, no-cache", age=70).action, ACTION_REVALIDATE)

    def test_fresh_within_lifetime_not_serve_stale(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=10).action, ACTION_STORE_FRESH)

    def test_malformed_swr_ignored(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=abc")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(decide("max-age=60, stale-while-revalidate=abc", age=61).action, ACTION_REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_lifetime(self):
        self.assertEqual(decide("no-store, max-age=600", age=0).action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_lifetime(self):
        self.assertEqual(decide("max-age=600", age=0, request="no-store").action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self):
        self.assertEqual(decide("no-store, max-age=1, stale-while-revalidate=99", age=5).action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self):
        self.assertEqual(decide("no-store, no-cache", age=0, request="no-cache").action, ACTION_BYPASS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-5")
        self.assertTrue(cc.max_age_malformed)
        self.assertIsNone(cc.max_age)

    def test_negative_max_age_is_stale(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-5"), shared=False), 0)

    def test_non_integer_max_age_is_malformed(self):
        self.assertTrue(parse_cache_control("max-age=1.5").max_age_malformed)

    def test_non_digit_unicode_rejected(self):
        self.assertIsNone(parse_delta_seconds("\u0661\u0662"))

    def test_missing_value_is_malformed(self):
        self.assertTrue(parse_cache_control("max-age").max_age_malformed)
        self.assertTrue(parse_cache_control("max-age=").max_age_malformed)

    def test_hex_and_plus_sign_rejected(self):
        self.assertIsNone(parse_delta_seconds("0x10"))
        self.assertIsNone(parse_delta_seconds("+5"))

    def test_malformed_s_maxage_in_shared_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=100, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_shared_decision_is_stale(self):
        self.assertEqual(decide("max-age=100, s-maxage=-1", age=1).action, ACTION_REVALIDATE)

    def test_malformed_max_age_is_stale(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=x"), shared=False), 0)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        self.assertTrue(parse_cache_control("max-age=5, max-age=6").max_age_malformed)

    def test_identical_duplicate_max_age_accepted(self):
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)

    def test_malformed_age_header_is_stale_without_crash(self):
        age = compute_current_age(age_header="-3", date=None, request_time=0, response_time=0, now=0)
        self.assertEqual(age, MAX_DELTA_SECONDS)
        self.assertEqual(
            decide_cache_action(
                request_cache_control=None,
                response_cache_control="max-age=60",
                shared=True,
                current_age=age,
            ).action,
            ACTION_REVALIDATE,
        )

    def test_non_numeric_age_header_does_not_crash(self):
        age = compute_current_age(age_header="abc", date=None, request_time=0, response_time=0, now=0)
        self.assertEqual(age, MAX_DELTA_SECONDS)


if __name__ == "__main__":
    unittest.main()
