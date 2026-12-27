import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d27o9a_111 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    compute_current_age,
    evaluate_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
    parse_http_date,
)

T0 = 1_700_000_000.0  # fixed epoch used as the request/response/now clock


def decide(response, *, shared=True, request=None, age=None, date=True, now_offset=0.0):
    return evaluate_cache_action(
        response_cache_control=response,
        request_cache_control=request,
        shared=shared,
        response_date=formatdate(T0, usegmt=True) if date else None,
        age_header=age,
        request_time=T0,
        response_time=T0,
        now=T0 + now_offset,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(cc.stale_while_revalidate, 5)

    def test_flag_directives_parsed(self):
        cc = parse_cache_control("no-cache, no-store, private, immutable")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.public)

    def test_public_parsed(self):
        self.assertTrue(parse_cache_control("public, max-age=1").public)

    def test_directive_names_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=7, S-MaxAge=9, No-Store, IMMUTABLE, Private")
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)

    def test_header_lines_joined(self):
        cc = parse_cache_control(["max-age=3", "no-cache"])
        self.assertEqual(cc.max_age, 3)
        self.assertTrue(cc.no_cache)

    def test_quoted_delta_seconds_accepted(self):
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_quoted_field_list_does_not_split_directives(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-A", max-age=8')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 8)

    def test_unknown_directives_recorded_not_fatal(self):
        cc = parse_cache_control("x-custom=1, max-age=2")
        self.assertEqual(cc.unknown, ("x-custom",))
        self.assertEqual(cc.max_age, 2)

    def test_none_header_is_empty(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, frozenset())


class TestClampAndDelta(unittest.TestCase):
    def test_value_above_two_pow_31_clamped(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), (2**31, True))

    def test_value_exactly_two_pow_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), (2**31, True))

    def test_huge_value_clamped_without_error(self):
        self.assertEqual(parse_cache_control("max-age=" + "9" * 40).max_age, MAX_DELTA_SECONDS)

    def test_clamped_value_used_as_lifetime(self):
        cc = parse_cache_control("max-age=99999999999")
        self.assertEqual(freshness_lifetime(cc, shared=False), MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def assert_malformed(self, header, name):
        cc = parse_cache_control(header)
        self.assertIn(name, cc.malformed)
        return cc

    def test_negative_max_age_is_malformed(self):
        cc = self.assert_malformed("max-age=-1", "max-age")
        self.assertIsNone(cc.max_age)

    def test_negative_s_maxage_is_malformed(self):
        cc = self.assert_malformed("s-maxage=-5", "s-maxage")
        self.assertIsNone(cc.s_maxage)

    def test_non_integer_max_age_is_malformed(self):
        self.assert_malformed("max-age=1.5", "max-age")

    def test_non_ascii_digits_are_malformed(self):
        self.assert_malformed("max-age=\u0661\u0662", "max-age")

    def test_plus_sign_is_malformed(self):
        self.assert_malformed("max-age=+5", "max-age")

    def test_empty_value_is_malformed(self):
        self.assert_malformed('max-age=""', "max-age")

    def test_missing_value_is_malformed(self):
        self.assert_malformed("max-age", "max-age")

    def test_stale_while_revalidate_malformed_is_ignored(self):
        cc = self.assert_malformed("max-age=10, stale-while-revalidate=x", "stale-while-revalidate")
        self.assertIsNone(cc.stale_while_revalidate)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        self.assert_malformed("max-age=1, max-age=2", "max-age")

    def test_identical_duplicate_max_age_is_fine(self):
        cc = parse_cache_control("max-age=4, max-age=4")
        self.assertEqual(cc.max_age, 4)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_never_raises(self):
        for header in ["", " , ,", '"', 'max-age="', "=", "max-age==3", "\x00"]:
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_age_header_contributes_zero(self):
        for age in ["-3", "2.5", "abc", ""]:
            with self.subTest(age=age):
                age_value = compute_current_age(
                    age_header=age, date_epoch=T0, request_time=T0,
                    response_time=T0, now=T0,
                )
                self.assertEqual(age_value, 0.0)

    def test_malformed_age_header_does_not_make_response_fresh(self):
        decision = decide("max-age=0", age="-100")
        self.assertEqual(decision.action, ACTION_REVALIDATE)


class TestSharedVsPrivate(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=500, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_malformed_s_maxage_is_stale_on_decision(self):
        decision = decide("max-age=500, s-maxage=-1", shared=True)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_shared_s_maxage_zero_is_stale(self):
        cc = parse_cache_control("max-age=500, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_max_age_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_freshness_directive_gives_zero_lifetime(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_shared_cache_bypasses_private_response(self):
        self.assertEqual(decide("private, max-age=60", shared=True).action, ACTION_BYPASS)

    def test_private_cache_stores_private_response(self):
        self.assertEqual(decide("private, max-age=60", shared=False).action, ACTION_STORE_FRESH)

    def test_shared_s_maxage_keeps_response_fresh(self):
        decision = decide("max-age=1, s-maxage=60", shared=True, now_offset=30)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)

    def test_private_cache_uses_max_age_not_s_maxage(self):
        decision = decide("max-age=1, s-maxage=60", shared=False, now_offset=30)
        self.assertEqual(decision.action, ACTION_REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self):
        decision = decide("no-store, max-age=600, s-maxage=600", shared=True)
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_response_no_store_beats_stale_while_revalidate(self):
        decision = decide("no-store, max-age=1, stale-while-revalidate=100", now_offset=5)
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_response(self):
        decision = decide("max-age=600", request="no-store")
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self):
        decision = decide("no-store, no-cache, max-age=1")
        self.assertEqual(decision.action, ACTION_BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_serve_stale_inside_window(self):
        decision = decide("max-age=10, stale-while-revalidate=60", now_offset=20)
        self.assertEqual(decision.action, ACTION_SERVE_STALE)

    def test_revalidate_after_window_expires(self):
        decision = decide("max-age=10, stale-while-revalidate=60", now_offset=70)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_window_boundary_is_exclusive(self):
        decision = decide("max-age=10, stale-while-revalidate=60", now_offset=70)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_no_window_means_revalidate(self):
        decision = decide("max-age=10", now_offset=20)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_stale_while_revalidate(self):
        decision = decide("max-age=10, stale-while-revalidate=60, must-revalidate", now_offset=20)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_uses_lifetime_from_s_maxage_in_shared(self):
        decision = decide("max-age=1000, s-maxage=10, stale-while-revalidate=60", now_offset=20)
        self.assertEqual(decision.action, ACTION_SERVE_STALE)

    def test_malformed_stale_while_revalidate_gives_no_window(self):
        decision = decide("max-age=10, stale-while-revalidate=-5", now_offset=20)
        self.assertEqual(decision.action, ACTION_REVALIDATE)


class TestCurrentAgeAndActions(unittest.TestCase):
    def test_age_header_adds_to_age(self):
        age = compute_current_age(age_header="30", date_epoch=T0, request_time=T0,
                                  response_time=T0, now=T0)
        self.assertEqual(age, 30.0)

    def test_resident_time_added(self):
        age = compute_current_age(age_header=None, date_epoch=T0, request_time=T0,
                                  response_time=T0, now=T0 + 12)
        self.assertEqual(age, 12.0)

    def test_old_date_header_raises_apparent_age(self):
        age = compute_current_age(age_header=None, date_epoch=T0 - 50, request_time=T0,
                                  response_time=T0, now=T0)
        self.assertEqual(age, 50.0)

    def test_missing_date_treated_as_response_time(self):
        decision = decide("max-age=10", date=False, now_offset=3)
        self.assertEqual(decision.current_age, 3.0)

    def test_parse_http_date_rejects_garbage(self):
        self.assertIsNone(parse_http_date("not a date"))
        self.assertIsNone(parse_http_date(None))

    def test_store_fresh_within_lifetime(self):
        self.assertEqual(decide("max-age=60", now_offset=59).action, ACTION_STORE_FRESH)

    def test_revalidate_at_lifetime(self):
        self.assertEqual(decide("max-age=60", now_offset=60).action, ACTION_REVALIDATE)

    def test_no_cache_forces_revalidate(self):
        self.assertEqual(decide("no-cache, max-age=600").action, ACTION_REVALIDATE)

    def test_request_no_cache_forces_revalidate(self):
        self.assertEqual(decide("max-age=600", request="no-cache").action, ACTION_REVALIDATE)

    def test_request_max_age_limits_freshness(self):
        decision = decide("max-age=600", request="max-age=5", now_offset=10)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_request_min_fresh_requires_remaining_lifetime(self):
        decision = decide("max-age=60", request="min-fresh=30", now_offset=40)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_decision_is_deterministic(self):
        first = decide("max-age=10, stale-while-revalidate=60", now_offset=20)
        second = decide("max-age=10, stale-while-revalidate=60", now_offset=20)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
