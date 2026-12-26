import unittest

from repo_ready.http_cache_validator_d26o7a_011 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

EMPTY = CacheControl()


class ParseDirectiveTests(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=20")
        self.assertEqual(cc.stale_while_revalidate, 20)

    def test_stale_if_error_parsed(self) -> None:
        self.assertEqual(parse_cache_control("stale-if-error=5").stale_if_error, 5)

    def test_flag_directives_parsed(self) -> None:
        cc = parse_cache_control(
            "no-cache, no-store, no-transform, must-revalidate, "
            "proxy-revalidate, public, immutable, only-if-cached"
        )
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.no_transform)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.only_if_cached)
        self.assertFalse(cc.private)

    def test_private_flag_parsed(self) -> None:
        self.assertTrue(parse_cache_control("private").private)

    def test_private_with_field_list_is_whole_response_private(self) -> None:
        self.assertTrue(parse_cache_control('private="Set-Cookie"').private)

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, NO-STORE, S-MAXAGE=10, Private")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 10)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_unknown_directive_recorded_not_fatal(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5")
        self.assertIn("x-custom", cc.unknown)
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_value_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_quoted_field_list_does_not_split_on_comma(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=7')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 7)

    def test_empty_and_none_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), EMPTY)
        self.assertEqual(parse_cache_control(""), EMPTY)

    def test_clamp_to_two_pow_31(self) -> None:
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_clamp_applies_to_s_maxage(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=3000000000").s_maxage, 2**31)


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_hex_or_word_max_age_is_malformed(self) -> None:
        for value in ("0x10", "ten", "+5", " ", ""):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_quoted_negative_is_malformed(self) -> None:
        self.assertIn("s-maxage", parse_cache_control('s-maxage="-3"').malformed)

    def test_malformed_stale_while_revalidate_is_malformed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=-5")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIn("stale-while-revalidate", cc.malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicate_max_age_is_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertNotIn("max-age", cc.malformed)

    def test_parse_delta_seconds_rejects_bad_input(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds("abc"))
        self.assertIsNone(parse_delta_seconds('"'))

    def test_compute_current_age_ignores_malformed_age_header(self) -> None:
        age = compute_current_age(
            now=110.0, response_time=100.0, request_time=100.0,
            date=100.0, age_value="-4",
        )
        self.assertEqual(age, 10.0)

    def test_malformed_headers_never_raise(self) -> None:
        for header in ('"', ",,,", "=", "max-age=\"", "private=\"a,b", "\\"):
            with self.subTest(header=header):
                parse_cache_control(header)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        decision = decide_cache_action(
            EMPTY, cc, shared=True, current_age=1.0
        )
        self.assertEqual(decision.action, ACTION_REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_expires_minus_date_used_without_max_age(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=1000.0, expires=1120.0), 120
        )

    def test_no_lifetime_information_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_age_grows_with_resident_time(self) -> None:
        age = compute_current_age(
            now=130.0, response_time=100.0, request_time=100.0, date=100.0
        )
        self.assertEqual(age, 30.0)

    def test_age_header_counts_when_larger_than_apparent_age(self) -> None:
        age = compute_current_age(
            now=100.0, response_time=100.0, request_time=100.0,
            date=100.0, age_value="50",
        )
        self.assertEqual(age, 50.0)

    def test_clock_skew_gives_zero_apparent_age(self) -> None:
        age = compute_current_age(
            now=100.0, response_time=100.0, request_time=100.0, date=200.0
        )
        self.assertEqual(age, 0.0)

    def test_age_header_clamped(self) -> None:
        age = compute_current_age(
            now=100.0, response_time=100.0, request_time=100.0,
            age_value="99999999999999",
        )
        self.assertEqual(age, float(2**31))


class DecisionTests(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self) -> None:
        resp = parse_cache_control("max-age=60")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=10)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_stale_without_grace_revalidates(self) -> None:
        resp = parse_cache_control("max-age=60")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=60)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_s_maxage_override_drives_shared_decision(self) -> None:
        resp = parse_cache_control("max-age=5, s-maxage=600")
        shared = decide_cache_action(EMPTY, resp, shared=True, current_age=100)
        private = decide_cache_action(EMPTY, resp, shared=False, current_age=100)
        self.assertEqual(shared.action, ACTION_STORE_FRESH)
        self.assertEqual(private.action, ACTION_REVALIDATE)

    def test_no_store_in_response_bypasses(self) -> None:
        resp = parse_cache_control("max-age=600, no-store")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_in_request_bypasses_even_when_fresh(self) -> None:
        req = parse_cache_control("no-store")
        resp = parse_cache_control("max-age=600")
        d = decide_cache_action(req, resp, shared=False, current_age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_precedes_stale_while_revalidate(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=100, no-store")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=20)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_precedes_no_cache(self) -> None:
        resp = parse_cache_control("no-cache, no-store")
        d = decide_cache_action(EMPTY, resp, shared=True, current_age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=35)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_stale_while_revalidate_boundary_is_inclusive(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=40)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_stale_while_revalidate_expires_after_window(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=41)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_zero_does_not_serve_stale_at_boundary(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=0")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=10)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=15)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_proxy_revalidate_blocks_only_shared(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30, proxy-revalidate")
        shared = decide_cache_action(EMPTY, resp, shared=True, current_age=15)
        private = decide_cache_action(EMPTY, resp, shared=False, current_age=15)
        self.assertEqual(shared.action, ACTION_REVALIDATE)
        self.assertEqual(private.action, ACTION_SERVE_STALE)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        resp = parse_cache_control("max-age=60, private")
        self.assertEqual(
            decide_cache_action(EMPTY, resp, shared=True, current_age=0).action,
            ACTION_BYPASS,
        )
        self.assertEqual(
            decide_cache_action(EMPTY, resp, shared=False, current_age=0).action,
            ACTION_STORE_FRESH,
        )

    def test_public_response_is_storable_in_shared_cache(self) -> None:
        resp = parse_cache_control("max-age=60, public")
        d = decide_cache_action(EMPTY, resp, shared=True, current_age=0)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        resp = parse_cache_control("max-age=600, no-cache")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        req = parse_cache_control("no-cache")
        resp = parse_cache_control("max-age=600")
        d = decide_cache_action(req, resp, shared=True, current_age=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        req = parse_cache_control("max-age=5")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(
            decide_cache_action(req, resp, shared=False, current_age=5).action,
            ACTION_STORE_FRESH,
        )
        self.assertEqual(
            decide_cache_action(req, resp, shared=False, current_age=6).action,
            ACTION_REVALIDATE,
        )

    def test_malformed_request_max_age_revalidates(self) -> None:
        req = parse_cache_control("max-age=-1")
        resp = parse_cache_control("max-age=600")
        d = decide_cache_action(req, resp, shared=False, current_age=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_response_max_age_is_stale_and_revalidates(self) -> None:
        resp = parse_cache_control("max-age=oops")
        d = decide_cache_action(EMPTY, resp, shared=False, current_age=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=5")
        first = decide_cache_action(EMPTY, resp, shared=True, current_age=12)
        second = decide_cache_action(EMPTY, resp, shared=True, current_age=12)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
