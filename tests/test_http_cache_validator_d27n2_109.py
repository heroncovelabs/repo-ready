import unittest

from repo_ready.http_cache_validator_d27n2_109 import (
    AGE_CLAMP,
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def decide(resp, *, shared=True, req=None, age_s=0.0, **kw):
    """Response stored at t=1000; request at 1000; now = 1000 + age_s."""
    base = dict(
        request_cache_control=req,
        response_cache_control=resp,
        shared=shared,
        request_time=1000.0,
        response_time=1000.0,
        now=1000.0 + age_s,
    )
    base.update(kw)
    return decide_cache_action(**base)


class ParseDirectiveTests(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=60, S-MAXAGE=30, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("max-age=10, STALE-WHILE-REVALIDATE=5")
        self.assertEqual(cc.stale_while_revalidate, 5)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=3600, IMMUTABLE").immutable)

    def test_private_and_public_parsed(self):
        self.assertTrue(parse_cache_control("Private").private)
        self.assertTrue(parse_cache_control("PUBLIC").public)

    def test_quoted_delta_seconds_accepted(self):
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["no-cache", "max-age=7"])
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 7)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=3, baz")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, frozenset())

    def test_none_and_empty_header(self):
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control("").max_age, None)

    def test_quoted_field_list_does_not_split_on_inner_comma(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=9')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 9)


class DeltaSecondsTests(unittest.TestCase):
    def test_values_above_2_31_clamp(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1000)), AGE_CLAMP)
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, AGE_CLAMP)

    def test_exactly_2_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_empty_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)

    def test_negative_value_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_digit_values_are_malformed(self):
        for raw in ("1.5", "abc", "+5", "0x10", "1e3", "10s", '"-3"', '""'):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))
                self.assertIn("max-age", parse_cache_control(f"max-age={raw}").malformed)

    def test_quoted_digits_are_accepted(self):
        self.assertEqual(parse_delta_seconds('"42"'), 42)

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicates_are_fine(self):
        self.assertEqual(parse_cache_control("max-age=10, max-age=10").max_age, 10)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)

    def test_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self):
        cc = parse_cache_control("max-age=600, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_max_age_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directives_gives_zero_lifetime(self):
        self.assertEqual(freshness_lifetime(parse_cache_control(None), shared=True), 0)

    def test_s_maxage_zero_is_valid_and_stale(self):
        cc = parse_cache_control("max-age=600, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_age_grows_with_resident_time(self):
        self.assertEqual(
            current_age(response_time=100, request_time=100, now=130), 30
        )

    def test_age_header_counts(self):
        self.assertEqual(
            current_age(response_time=100, request_time=100, now=105, age="20"), 25
        )

    def test_apparent_age_from_date_header(self):
        # Date is 50s before the response arrived: apparent age dominates.
        self.assertEqual(
            current_age(response_time=100, request_time=100, now=100, date=50), 50
        )

    def test_malformed_age_header_is_infinite(self):
        self.assertEqual(current_age(response_time=0, request_time=0, now=0, age="-3"), float("inf"))

    def test_negative_age_header_never_crashes_decision(self):
        d = decide("max-age=100", age="-1")
        self.assertEqual(d.action, REVALIDATE)


class ActionTests(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self):
        d = decide("max-age=60", age_s=10)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_expired_response_must_revalidate(self):
        self.assertEqual(decide("max-age=60", age_s=60).action, REVALIDATE)

    def test_shared_uses_s_maxage_for_action(self):
        # max-age would be fresh at 100s, but s-maxage=30 makes it stale for shared.
        self.assertEqual(decide("max-age=600, s-maxage=30", shared=True, age_s=100).action, REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=30", shared=False, age_s=100).action, STORE_FRESH)

    def test_malformed_s_maxage_in_shared_is_stale_not_max_age(self):
        d = decide("max-age=600, s-maxage=x", shared=True, age_s=1)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_s_maxage_is_ignored_by_private_cache(self):
        self.assertEqual(decide("max-age=600, s-maxage=x", shared=False, age_s=1).action, STORE_FRESH)

    def test_no_store_response_bypasses_even_when_fresh(self):
        self.assertEqual(decide("max-age=600, no-store", age_s=0).action, BYPASS)

    def test_no_store_request_bypasses_even_when_fresh(self):
        d = decide("max-age=600", req="no-store", age_s=0, shared=False)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(d.reason, "request no-store")

    def test_no_store_beats_stale_while_revalidate(self):
        self.assertEqual(decide("max-age=1, stale-while-revalidate=99, no-store", age_s=2).action, BYPASS)

    def test_no_cache_forces_revalidation_even_when_fresh(self):
        self.assertEqual(decide("max-age=600, no-cache", age_s=0).action, REVALIDATE)

    def test_request_no_cache_forces_revalidation(self):
        self.assertEqual(decide("max-age=600", req="No-Cache", age_s=0).action, REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self):
        d = decide("max-age=10, stale-while-revalidate=30", age_s=25)
        self.assertEqual(d.action, SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self):
        self.assertEqual(decide("max-age=10, stale-while-revalidate=30", age_s=41).action, REVALIDATE)

    def test_stale_while_revalidate_boundary_is_inclusive(self):
        self.assertEqual(decide("max-age=10, stale-while-revalidate=30", age_s=40).action, SERVE_STALE)

    def test_malformed_stale_while_revalidate_is_not_used(self):
        self.assertEqual(decide("max-age=10, stale-while-revalidate=-1", age_s=12).action, REVALIDATE)

    def test_must_revalidate_disables_stale_while_revalidate(self):
        self.assertEqual(decide("max-age=10, stale-while-revalidate=30, must-revalidate", age_s=12).action, REVALIDATE)

    def test_private_response_bypassed_by_shared_cache(self):
        self.assertEqual(decide("max-age=600, private", shared=True).action, BYPASS)

    def test_private_response_allowed_in_private_cache(self):
        self.assertEqual(decide("max-age=600, private", shared=False).action, STORE_FRESH)

    def test_authorized_request_bypasses_shared_cache_without_public(self):
        d = decide("max-age=600", shared=True, authorization=True)
        self.assertEqual(d.action, BYPASS)

    def test_authorized_request_allowed_with_public(self):
        self.assertEqual(decide("max-age=600, public", shared=True, authorization=True).action, STORE_FRESH)

    def test_request_max_age_limits_freshness(self):
        self.assertEqual(decide("max-age=600", req="max-age=5", age_s=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", req="max-age=5", age_s=3).action, STORE_FRESH)

    def test_request_max_age_blocks_stale_while_revalidate(self):
        d = decide("max-age=10, stale-while-revalidate=30", req="max-age=11", age_s=12)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_request_max_age_is_treated_as_zero(self):
        self.assertEqual(decide("max-age=600", req="max-age=bad", age_s=1).action, REVALIDATE)

    def test_malformed_age_header_forces_revalidation(self):
        self.assertEqual(decide("max-age=600", age="1.5", age_s=0).action, REVALIDATE)

    def test_huge_max_age_clamped_still_fresh_at_normal_age(self):
        d = decide("max-age=99999999999", age_s=5)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, AGE_CLAMP)

    def test_decisions_are_deterministic(self):
        a = decide("max-age=10, stale-while-revalidate=5", age_s=12)
        b = decide("max-age=10, stale-while-revalidate=5", age_s=12)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
