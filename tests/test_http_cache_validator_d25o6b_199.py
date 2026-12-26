import unittest

from repo_ready.http_cache_validator_d25o6b_199 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

DATE = "Wed, 21 Oct 2015 07:28:00 GMT"
DATE_TS = 1445412480.0  # epoch seconds of DATE


def decide(resp_cc=None, *, shared=True, req_cc=None, extra=None, age=0.0):
    """Decide for a response received at DATE_TS, evaluated ``age`` seconds later."""
    resp = {"Date": DATE}
    if resp_cc is not None:
        resp["Cache-Control"] = resp_cc
    resp.update(extra or {})
    req = {"Cache-Control": req_cc} if req_cc is not None else {}
    return decide_cache_action(
        req,
        resp,
        shared=shared,
        request_time=DATE_TS,
        response_time=DATE_TS,
        now=DATE_TS + age,
    )


class ParseDirectivesTests(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("stale-while-revalidate=15")
        self.assertEqual(cc.stale_while_revalidate, 15)

    def test_no_cache_parsed(self):
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_parsed(self):
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_private_parsed(self):
        self.assertTrue(parse_cache_control("private").private)

    def test_public_parsed(self):
        self.assertTrue(parse_cache_control("public").public)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MAXAGE=7, No-Cache, NO-STORE, Private, Stale-While-Revalidate=3, IMMUTABLE")
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (5, 7, 3))
        self.assertTrue(cc.no_cache and cc.no_store and cc.private and cc.immutable)

    def test_quoted_delta_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_multiple_field_lines_combined(self):
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_none_and_empty_give_no_directives(self):
        self.assertEqual(parse_cache_control(None).present, frozenset())
        self.assertEqual(parse_cache_control("").present, frozenset())

    def test_quoted_field_name_list_does_not_split_on_comma(self):
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=9')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 9)


class DeltaSecondsTests(unittest.TestCase):
    def test_digits_are_valid(self):
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("00042"), 42)

    def test_value_above_two_to_31_counts_as_two_to_31(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)

    def test_value_equal_to_two_to_31_is_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_very_long_digit_string_is_clamped_without_error(self):
        self.assertEqual(parse_delta_seconds("9" * 5000), 2**31)

    def test_large_max_age_clamped_in_directive(self):
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)

    def test_quoted_digits_are_valid(self):
        self.assertEqual(parse_delta_seconds('"17"'), 17)

    def test_negative_is_malformed(self):
        self.assertIsNone(parse_delta_seconds("-1"))

    def test_fraction_is_malformed(self):
        self.assertIsNone(parse_delta_seconds("1.5"))

    def test_plus_sign_is_malformed(self):
        self.assertIsNone(parse_delta_seconds("+5"))

    def test_empty_and_missing_are_malformed(self):
        self.assertIsNone(parse_delta_seconds(""))
        self.assertIsNone(parse_delta_seconds('""'))
        self.assertIsNone(parse_delta_seconds(None))

    def test_non_ascii_digits_are_malformed(self):
        self.assertIsNone(parse_delta_seconds("\u0665"))

    def test_padded_inside_quotes_is_malformed(self):
        self.assertIsNone(parse_delta_seconds('" 5"'))

    def test_non_numeric_is_malformed(self):
        self.assertIsNone(parse_delta_seconds("ten"))


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_recorded_as_malformed_without_crash(self):
        cc = parse_cache_control("max-age=-5")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_missing_max_age_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)

    def test_empty_max_age_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)

    def test_non_integer_s_maxage_is_malformed(self):
        self.assertIn("s-maxage", parse_cache_control("s-maxage=abc").malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_equal_duplicate_max_age_is_valid(self):
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_age_header_is_stale_without_crash(self):
        age = current_age(
            {"Date": DATE, "Age": "-3"},
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS,
        )
        self.assertEqual(age, 2**31)
        self.assertEqual(decide("max-age=60", extra={"Age": "-3"}).action, REVALIDATE)

    def test_malformed_max_age_gives_zero_lifetime_and_revalidates(self):
        d = decide("max-age=-1")
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_request_max_age_revalidates(self):
        self.assertEqual(decide("max-age=600", req_cc="max-age=x").action, REVALIDATE)

    def test_garbage_directives_do_not_raise(self):
        for raw in [",,,", "=", "=5", '"', 'max-age="', "max-age==5", "\x00\xff"]:
            with self.subTest(raw=raw):
                parse_cache_control(raw)
                decide(raw)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_shared_s_maxage_overrides_max_age(self):
        cc = parse_cache_control("max-age=600, s-maxage=60")
        self.assertEqual(freshness_lifetime(cc, {}, shared=True), 60)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=600, s-maxage=60")
        self.assertEqual(freshness_lifetime(cc, {}, shared=False), 600)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=600, s-maxage=bad")
        self.assertEqual(freshness_lifetime(cc, {}, shared=False), 600)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, {}, shared=True), 0)
        self.assertEqual(decide("max-age=600, s-maxage=-1").action, REVALIDATE)

    def test_expires_used_without_max_age(self):
        cc = parse_cache_control(None)
        hdrs = {"Date": DATE, "Expires": "Wed, 21 Oct 2015 07:30:00 GMT"}
        self.assertEqual(freshness_lifetime(cc, hdrs, shared=True), 120)

    def test_no_freshness_information_gives_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control(None), {}, shared=True), 0)

    def test_invalid_expires_gives_zero(self):
        hdrs = {"Date": DATE, "Expires": "0"}
        self.assertEqual(freshness_lifetime(parse_cache_control(None), hdrs, shared=False), 0)

    def test_current_age_uses_age_header_and_resident_time(self):
        age = current_age(
            {"Date": DATE, "Age": "10"},
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 5,
        )
        self.assertEqual(age, 15)


class DecisionTests(unittest.TestCase):
    def test_fresh_response_store_fresh(self):
        self.assertEqual(decide("max-age=60", age=10).action, STORE_FRESH)

    def test_stale_response_revalidates(self):
        self.assertEqual(decide("max-age=60", age=61).action, REVALIDATE)

    def test_shared_uses_s_maxage_for_freshness(self):
        self.assertEqual(decide("max-age=600, s-maxage=5", age=10, shared=True).action, REVALIDATE)

    def test_private_uses_max_age_not_s_maxage(self):
        self.assertEqual(decide("max-age=600, s-maxage=5", age=10, shared=False).action, STORE_FRESH)

    def test_private_response_is_bypassed_by_shared_cache_only(self):
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_no_cache_always_revalidates_even_when_fresh(self):
        self.assertEqual(decide("no-cache, max-age=60", age=1).action, REVALIDATE)

    def test_request_no_cache_revalidates(self):
        self.assertEqual(decide("max-age=60", req_cc="no-cache", age=1).action, REVALIDATE)

    def test_request_max_age_limits_freshness(self):
        self.assertEqual(decide("max-age=600", req_cc="max-age=5", age=10).action, REVALIDATE)

    def test_decision_is_deterministic(self):
        first = decide("max-age=60, stale-while-revalidate=30", age=70)
        second = decide("max-age=60, stale-while-revalidate=30", age=70)
        self.assertEqual(first, second)


class NoStorePrecedenceTests(unittest.TestCase):
    def test_response_no_store_beats_fresh_max_age(self):
        self.assertEqual(decide("no-store, max-age=600", age=1).action, BYPASS)

    def test_response_no_store_beats_valid_s_maxage(self):
        self.assertEqual(decide("no-store, s-maxage=600", age=1).action, BYPASS)

    def test_response_no_store_beats_stale_while_revalidate(self):
        self.assertEqual(
            decide("no-store, max-age=10, stale-while-revalidate=600", age=20).action, BYPASS
        )

    def test_request_no_store_beats_fresh_response(self):
        self.assertEqual(decide("max-age=600", req_cc="no-store", age=1).action, BYPASS)

    def test_no_store_reported_before_no_cache(self):
        self.assertEqual(decide("no-store, no-cache").action, BYPASS)


class StaleWhileRevalidateTests(unittest.TestCase):
    def test_inside_window_serves_stale(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=70).action, SERVE_STALE
        )

    def test_window_boundary_is_inclusive(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=90).action, SERVE_STALE
        )

    def test_after_window_revalidates(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=91).action, REVALIDATE
        )

    def test_without_directive_stale_revalidates(self):
        self.assertEqual(decide("max-age=60", age=61).action, REVALIDATE)

    def test_malformed_swr_opens_no_window(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=x", age=61).action, REVALIDATE
        )

    def test_must_revalidate_disables_window(self):
        self.assertEqual(
            decide("max-age=60, must-revalidate, stale-while-revalidate=30", age=70).action,
            REVALIDATE,
        )

    def test_malformed_s_maxage_with_swr_serves_stale_within_window(self):
        self.assertEqual(
            decide("s-maxage=-1, stale-while-revalidate=30", age=10).action, SERVE_STALE
        )

    def test_fresh_response_ignores_window(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=5).action, STORE_FRESH
        )


if __name__ == "__main__":
    unittest.main()
