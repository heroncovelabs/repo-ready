import unittest

from repo_ready.http_cache_validator_d26o7b_174 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_000_000.0  # request and response time for the basic scenarios


def decide(cc, *, age=0.0, shared=True, req_cc=None, age_header=None, date=None):
    """Decide for a response whose current age is ``age`` seconds."""
    return decide_cache_action(
        cc,
        shared=shared,
        now=T0 + age,
        request_time=T0,
        response_time=T0,
        date=date,
        age_header=age_header,
        request_cache_control=req_cc,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("stale-while-revalidate=15")
        self.assertEqual(cc.stale_while_revalidate, 15)

    def test_flags_parsed(self):
        cc = parse_cache_control("no-cache, no-store, private, immutable")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.public)

    def test_public_parsed(self):
        self.assertTrue(parse_cache_control("public").public)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Cache, PRIVATE, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)

    def test_quoted_delta_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="45"').max_age, 45)

    def test_quoted_field_list_does_not_split_on_comma(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=7, extension")
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, frozenset())

    def test_empty_and_none_header(self):
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control("").malformed, frozenset())

    def test_value_above_limit_clamped(self):
        self.assertEqual(
            parse_cache_control(f"max-age={2**31 + 1000}").max_age, MAX_DELTA_SECONDS
        )

    def test_value_exactly_at_limit_kept(self):
        self.assertEqual(parse_cache_control("max-age=2147483648").max_age, 2**31)

    def test_huge_value_clamped_without_error(self):
        cc = parse_cache_control("max-age=" + "9" * 400)
        self.assertEqual(cc.max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_negative_s_maxage_is_malformed(self):
        cc = parse_cache_control('s-maxage="-5"')
        self.assertIsNone(cc.s_maxage)
        self.assertIn("s-maxage", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=1.5")
        self.assertIn("max-age", cc.malformed)

    def test_alphabetic_value_is_malformed(self):
        cc = parse_cache_control("max-age=abc")
        self.assertIn("max-age", cc.malformed)

    def test_plus_sign_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=+5").malformed)

    def test_unicode_digits_are_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=\u0662").malformed)

    def test_missing_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age").malformed)
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=""').malformed)

    def test_stale_while_revalidate_malformed(self):
        cc = parse_cache_control("stale-while-revalidate=-3")
        self.assertIn("stale-while-revalidate", cc.malformed)
        self.assertIsNone(cc.stale_while_revalidate)

    def test_conflicting_repeated_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_repeated_max_age_is_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_never_raises(self):
        for header in ['max-age="', "max-age=\\", "=", ",,,", 'max-age="\\"', "s-maxage=--1"]:
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_age_header_counts_as_zero(self):
        age = current_age(
            response_time=T0, request_time=T0, now=T0 + 5, age_header="-7"
        )
        self.assertEqual(age, 5)

    def test_malformed_age_header_does_not_crash_decision(self):
        d = decide("max-age=100", age_header="abc")
        self.assertEqual(d.action, ACTION_STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_s_maxage_over_max_age(self):
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_private_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_private_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_malformed_s_maxage_gives_stale_decision(self):
        d = decide("max-age=100, s-maxage=abc", age=1, shared=True)
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_private_malformed_s_maxage_still_uses_max_age_in_decision(self):
        d = decide("max-age=100, s-maxage=abc", age=1, shared=False)
        self.assertEqual(d.freshness_lifetime, 100)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_malformed_max_age_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=-2")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directives_gives_zero_lifetime(self):
        self.assertEqual(freshness_lifetime(parse_cache_control(None), shared=True), 0)

    def test_clamped_lifetime(self):
        cc = parse_cache_control("s-maxage=99999999999")
        self.assertEqual(freshness_lifetime(cc, shared=True), 2**31)


class TestCurrentAge(unittest.TestCase):
    def test_age_grows_with_residence_time(self):
        age = current_age(response_time=T0, request_time=T0, now=T0 + 42)
        self.assertEqual(age, 42)

    def test_age_header_adds_to_age(self):
        age = current_age(
            response_time=T0, request_time=T0, now=T0 + 10, age_header="30"
        )
        self.assertEqual(age, 40)

    def test_apparent_age_from_date_used_when_larger(self):
        age = current_age(
            response_time=T0, request_time=T0, now=T0, date=T0 - 50, age_header="5"
        )
        self.assertEqual(age, 50)

    def test_age_header_clamped(self):
        age = current_age(
            response_time=T0, request_time=T0, now=T0, age_header="9" * 30
        )
        self.assertEqual(age, 2**31)


class TestStoreFreshAndRevalidate(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self):
        self.assertEqual(decide("max-age=60", age=59).action, ACTION_STORE_FRESH)

    def test_response_at_lifetime_is_stale(self):
        self.assertEqual(decide("max-age=60", age=60).action, ACTION_REVALIDATE)

    def test_no_freshness_info_revalidates(self):
        self.assertEqual(decide(None, age=0).action, ACTION_REVALIDATE)

    def test_response_no_cache_always_revalidates(self):
        self.assertEqual(decide("no-cache, max-age=60", age=1).action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates(self):
        d = decide("max-age=60", age=1, req_cc="no-cache")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self):
        d = decide("max-age=60", age=10, req_cc="max-age=5")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_satisfied_is_fresh(self):
        d = decide("max-age=60", age=3, req_cc="max-age=5")
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_malformed_request_max_age_revalidates(self):
        d = decide("max-age=60", age=1, req_cc="max-age=-1")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_immutable_fresh_response_stored_fresh(self):
        self.assertEqual(
            decide("max-age=31536000, immutable", age=5).action, ACTION_STORE_FRESH
        )


class TestSharedVersusPrivate(unittest.TestCase):
    def test_shared_s_maxage_expires_before_max_age(self):
        d = decide("max-age=100, s-maxage=10", age=20, shared=True)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_private_same_response_still_fresh(self):
        d = decide("max-age=100, s-maxage=10", age=20, shared=False)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_private_response_bypassed_by_shared_cache(self):
        d = decide("private, max-age=100", age=1, shared=True)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_response_stored_by_private_cache(self):
        d = decide("private, max-age=100", age=1, shared=False)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_public_response_stored_by_shared_cache(self):
        d = decide("public, max-age=100", age=1, shared=True)
        self.assertEqual(d.action, ACTION_STORE_FRESH)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self):
        d = decide("no-store, max-age=100", age=0, shared=False)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_response_no_store_beats_s_maxage(self):
        d = decide("no-store, s-maxage=100", age=0, shared=True)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_request_no_store_bypasses(self):
        d = decide("max-age=100", age=0, req_cc="no-store")
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self):
        d = decide("no-store, max-age=1, stale-while-revalidate=60", age=5)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self):
        d = decide("no-store, no-cache", age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_is_case_insensitive(self):
        d = decide("NO-STORE", age=0)
        self.assertEqual(d.action, ACTION_BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_within_window_serves_stale(self):
        d = decide("max-age=10, stale-while-revalidate=30", age=25)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_stale_at_window_edge_serves_stale(self):
        d = decide("max-age=10, stale-while-revalidate=30", age=40)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_stale_past_window_revalidates(self):
        d = decide("max-age=10, stale-while-revalidate=30", age=41)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_fresh_response_not_marked_serve_stale(self):
        d = decide("max-age=10, stale-while-revalidate=30", age=5)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_no_cache_disables_stale_while_revalidate(self):
        d = decide("no-cache, max-age=10, stale-while-revalidate=30", age=15)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_swr_gives_no_window(self):
        d = decide("max-age=10, stale-while-revalidate=-1", age=11)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_shared_stale_window_uses_s_maxage_lifetime(self):
        d = decide("max-age=100, s-maxage=10, stale-while-revalidate=20", age=25, shared=True)
        self.assertEqual(d.action, ACTION_SERVE_STALE)


class TestDecisionFields(unittest.TestCase):
    def test_decision_reports_lifetime_and_age(self):
        d = decide("max-age=60", age=12)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 12)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_decision_is_deterministic(self):
        first = decide("max-age=10, stale-while-revalidate=5", age=12)
        second = decide("max-age=10, stale-while-revalidate=5", age=12)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
