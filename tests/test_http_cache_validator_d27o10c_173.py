import unittest

from repo_ready.http_cache_validator_d27o10c_173 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


def decide(response, *, request=None, shared=True, age=0, age_header=None):
    """Response stored at t=0; evaluated at t=age."""
    return decide_cache_action(
        response,
        request=request,
        shared=shared,
        age_header=age_header,
        response_time=0,
        now=age,
    )


class TestParsing(unittest.TestCase):
    def test_max_age_parsed(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Cache, NO-STORE, Stale-While-Revalidate=9, IMMUTABLE, Private, PUBLIC")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertEqual(cc.stale_while_revalidate, 9)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_quoted_seconds_accepted(self):
        cc = parse_cache_control('max-age="30"')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, frozenset())

    def test_request_and_response_both_parse(self):
        self.assertTrue(parse_cache_control("No-Store").no_store)
        self.assertTrue(parse_cache_control(["no-cache", "max-age=1"]).no_cache)

    def test_none_and_empty_are_empty(self):
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))
        self.assertIsNone(parse_cache_control(None).max_age)

    def test_unknown_directives_recorded_not_fatal(self):
        cc = parse_cache_control("max-age=3, x-custom, must-revalidate")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.unknown, ("x-custom", "must-revalidate"))

    def test_large_seconds_clamped_to_2_31(self):
        cc = parse_cache_control(f"max-age={2**40}, s-maxage={2**31 + 1}")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)
        self.assertEqual(cc.s_maxage, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)

    def test_quoted_string_with_comma_not_split(self):
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=4')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 4)
        self.assertEqual(cc.unknown, ())


class TestSMaxageOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self):
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(freshness_lifetime(parse_cache_control(resp), shared=True), 100)
        self.assertEqual(decide(resp, age=50).action, ACTION_STORE_FRESH)

    def test_shared_cache_s_maxage_expiry_is_stale(self):
        resp = "max-age=1000, s-maxage=10"
        self.assertEqual(decide(resp, age=11).action, ACTION_REVALIDATE)

    def test_private_cache_ignores_s_maxage(self):
        resp = "max-age=10, s-maxage=100"
        cc = parse_cache_control(resp)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(resp, shared=False, age=50).action, ACTION_REVALIDATE)

    def test_private_cache_ignores_malformed_s_maxage(self):
        resp = "max-age=10, s-maxage=-1"
        self.assertEqual(freshness_lifetime(parse_cache_control(resp), shared=False), 10)
        self.assertEqual(decide(resp, shared=False, age=5).action, ACTION_STORE_FRESH)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self):
        resp = "max-age=100, s-maxage=abc"
        cc = parse_cache_control(resp)
        self.assertIn("s-maxage", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(decide(resp, shared=True, age=1).action, ACTION_REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_fresh_response(self):
        self.assertEqual(decide("max-age=100, no-store", age=1).action, ACTION_BYPASS)

    def test_request_no_store_bypasses_fresh_response(self):
        self.assertEqual(decide("max-age=100", request="no-store", age=1).action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self):
        resp = "max-age=1, stale-while-revalidate=100, no-store"
        self.assertEqual(decide(resp, age=5).action, ACTION_BYPASS)

    def test_no_store_beats_private_check_and_no_cache(self):
        self.assertEqual(decide("private, no-cache, no-store", age=1).action, ACTION_BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_serves_stale(self):
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide(resp, age=25).action, ACTION_SERVE_STALE)

    def test_stale_after_window_revalidates(self):
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide(resp, age=40).action, ACTION_REVALIDATE)

    def test_window_boundary_is_exclusive(self):
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide(resp, age=39).action, ACTION_SERVE_STALE)
        self.assertEqual(decide(resp, age=40).action, ACTION_REVALIDATE)

    def test_request_no_cache_prevents_serving_stale(self):
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide(resp, request="no-cache", age=25).action, ACTION_REVALIDATE)

    def test_malformed_stale_while_revalidate_gives_no_window(self):
        resp = "max-age=10, stale-while-revalidate=1.5"
        cc = parse_cache_control(resp)
        self.assertIn("stale-while-revalidate", cc.malformed)
        self.assertEqual(decide(resp, age=11).action, ACTION_REVALIDATE)


class TestFreshnessAndActions(unittest.TestCase):
    def test_fresh_response_stored(self):
        d = decide("max-age=60", age=59)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 59)

    def test_age_equal_to_lifetime_is_stale(self):
        self.assertEqual(decide("max-age=60", age=60).action, ACTION_REVALIDATE)

    def test_no_directive_means_stale(self):
        self.assertEqual(decide("public", age=0).action, ACTION_REVALIDATE)

    def test_response_no_cache_forces_revalidation(self):
        self.assertEqual(decide("max-age=60, no-cache", age=1).action, ACTION_REVALIDATE)

    def test_private_response_bypasses_shared_cache_only(self):
        self.assertEqual(decide("private, max-age=60", shared=True, age=1).action, ACTION_BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_request_no_cache_revalidates_fresh_response(self):
        self.assertEqual(decide("max-age=60", request="no-cache", age=1).action, ACTION_REVALIDATE)

    def test_immutable_fresh_not_revalidated_on_reload(self):
        self.assertEqual(decide("max-age=60, immutable", request="no-cache", age=1).action, ACTION_STORE_FRESH)

    def test_request_max_age_limits_freshness(self):
        self.assertEqual(decide("max-age=60", request="max-age=5", age=10).action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=60", request="max-age=20", age=10).action, ACTION_STORE_FRESH)

    def test_age_header_counts_toward_age(self):
        d = decide("max-age=60", age=10, age_header="55")
        self.assertEqual(d.current_age, 65)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_decision_is_deterministic(self):
        first = decide("max-age=10, stale-while-revalidate=5", age=12)
        second = decide("max-age=10, stale-while-revalidate=5", age=12)
        self.assertEqual(first, second)

    def test_current_age_adds_resident_time(self):
        self.assertEqual(current_age(age_header="3", response_time=100, now=110.9), 13)
        self.assertEqual(current_age(age_header=None, response_time=100, now=50), 0)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(decide("max-age=-5", age=0).action, ACTION_REVALIDATE)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("max-age=1.5", "max-age=abc", "max-age=+3", "max-age=0x10", "max-age=", "max-age", 'max-age=""', "max-age=\u0661"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(raw)
                self.assertIn("max-age", cc.malformed)
                self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_stale(self):
        self.assertEqual(decide("max-age=oops", age=0).action, ACTION_REVALIDATE)

    def test_missing_s_maxage_value_is_malformed(self):
        cc = parse_cache_control("s-maxage")
        self.assertIn("s-maxage", cc.malformed)

    def test_duplicate_conflicting_values_are_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_duplicate_identical_values_are_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_age_header_counts_as_zero(self):
        self.assertEqual(parse_age_header("-4"), 0)
        self.assertEqual(parse_age_header("soon"), 0)
        self.assertEqual(parse_age_header("12"), 12)

    def test_non_string_inputs_do_not_crash(self):
        self.assertEqual(parse_cache_control(b"max-age=4").max_age, 4)
        self.assertEqual(parse_cache_control(12345).unknown, ("12345",))
        self.assertIn("max-age", parse_cache_control(["max-age=x"]).malformed)

    def test_empty_tokens_ignored(self):
        cc = parse_cache_control(" , ,max-age=7,, ")
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, frozenset())


if __name__ == "__main__":
    unittest.main()
