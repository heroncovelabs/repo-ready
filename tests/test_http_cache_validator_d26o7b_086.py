import unittest

from repo_ready.http_cache_validator_d26o7b_086 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    DELTA_SECONDS_MAX,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

EMPTY = parse_cache_control(None)


def _fresh_decision(resp_header, *, shared, age=0.0, req_header=None):
    resp = parse_cache_control(resp_header)
    req = parse_cache_control(req_header)
    return decide(req, resp, shared=shared, age=age)


class ParseDirectivesTests(unittest.TestCase):
    """C1: request and response directives are parsed case-insensitively."""

    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("stale-while-revalidate=120")
        self.assertEqual(cc.stale_while_revalidate, 120)

    def test_no_cache_parsed(self):
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_parsed(self):
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_public_parsed(self):
        cc = parse_cache_control("public")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_private_parsed(self):
        cc = parse_cache_control("private")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_private_field_list_parsed(self):
        cc = parse_cache_control('private="Set-Cookie, X-Token"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, frozenset({"set-cookie", "x-token"}))

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Cache, NO-STORE, Immutable, PRIVATE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_bytes_header_value_accepted(self):
        self.assertEqual(parse_cache_control(b"max-age=7").max_age, 7)

    def test_request_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_quoted_delta_seconds_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=3, must-understand")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.invalid, frozenset())

    def test_empty_and_none_headers(self):
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))
        self.assertIsNone(EMPTY.max_age)

    def test_clamped_to_2_pow_31(self):
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, DELTA_SECONDS_MAX)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)

    def test_value_at_limit_unchanged(self):
        self.assertEqual(parse_delta_seconds(str(2**31 - 1)), 2**31 - 1)


class FreshnessAndAgeTests(unittest.TestCase):
    """C2: freshness lifetime, current age, and actions for shared vs private caches."""

    def test_private_cache_uses_max_age(self):
        resp = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(resp, shared=False), 100)

    def test_shared_cache_uses_max_age_without_s_maxage(self):
        resp = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(resp, shared=True), 100)

    def test_no_explicit_lifetime_is_zero(self):
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)
        self.assertEqual(freshness_lifetime(EMPTY, shared=False), 0)

    def test_current_age_no_age_header_and_no_delay(self):
        age = current_age(
            age_header=None, date=1000.0, request_time=1000.0, response_time=1000.0, now=1000.0
        )
        self.assertEqual(age, 0.0)

    def test_current_age_includes_age_header_and_resident_time(self):
        age = current_age(
            age_header="30", date=1000.0, request_time=1000.0, response_time=1000.0, now=1010.0
        )
        self.assertEqual(age, 40.0)

    def test_current_age_uses_apparent_age_when_larger(self):
        # Response Date is 50s before it was received: apparent age 50 wins over Age 10.
        age = current_age(
            age_header="10", date=950.0, request_time=1000.0, response_time=1000.0, now=1000.0
        )
        self.assertEqual(age, 50.0)

    def test_current_age_clock_skew_does_not_go_negative(self):
        age = current_age(
            age_header=None, date=None, request_time=1000.0, response_time=1000.0, now=900.0
        )
        self.assertEqual(age, 0.0)

    def test_store_fresh_when_age_below_lifetime(self):
        d = _fresh_decision("max-age=60", shared=False, age=10)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_revalidate_when_stale_without_swr(self):
        d = _fresh_decision("max-age=60", shared=True, age=60)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_serve_stale_within_swr_window(self):
        d = _fresh_decision("max-age=60, stale-while-revalidate=30", shared=False, age=80)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_revalidate_after_swr_window(self):
        d = _fresh_decision("max-age=60, stale-while-revalidate=30", shared=False, age=91)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_serve_stale(self):
        d = _fresh_decision("max-age=60, stale-while-revalidate=30, must-revalidate", shared=False, age=70)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_bypass_for_shared_cache_with_private_response(self):
        d = _fresh_decision("private, max-age=60", shared=True, age=1)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_cache_may_store_private_response(self):
        d = _fresh_decision("private, max-age=60", shared=False, age=1)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_request_no_cache_forces_revalidate(self):
        d = _fresh_decision("max-age=60", shared=False, age=1, req_header="no-cache")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_response_no_cache_forces_revalidate(self):
        d = _fresh_decision("max-age=60, no-cache", shared=False, age=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_caps_lifetime(self):
        d = _fresh_decision("max-age=60", shared=False, age=10, req_header="max-age=5")
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_unknown_age_forces_revalidate(self):
        d = _fresh_decision("max-age=60", shared=False, age=None)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_decisions_are_deterministic(self):
        first = _fresh_decision("max-age=60, stale-while-revalidate=30", shared=True, age=75)
        second = _fresh_decision("max-age=60, stale-while-revalidate=30", shared=True, age=75)
        self.assertEqual(first, second)


class NoStorePrecedenceTests(unittest.TestCase):
    """C4: no-store wins over freshness, swr and s-maxage."""

    def test_response_no_store_beats_fresh_max_age(self):
        d = _fresh_decision("no-store, max-age=600", shared=False, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_response_no_store_beats_stale_while_revalidate(self):
        d = _fresh_decision("no-store, max-age=10, stale-while-revalidate=600", shared=False, age=20)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_response_no_store_beats_s_maxage_in_shared_cache(self):
        d = _fresh_decision("no-store, s-maxage=600", shared=True, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_response(self):
        d = _fresh_decision("max-age=600", shared=False, age=0, req_header="no-store")
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_lifetime_is_zero(self):
        resp = parse_cache_control("no-store, max-age=600")
        self.assertEqual(freshness_lifetime(resp, shared=False), 0)


class SMaxageOverrideTests(unittest.TestCase):
    """C4: s-maxage overrides max-age in shared caches only."""

    def test_shared_cache_uses_s_maxage_over_max_age(self):
        resp = parse_cache_control("max-age=600, s-maxage=10")
        self.assertEqual(freshness_lifetime(resp, shared=True), 10)

    def test_private_cache_ignores_s_maxage(self):
        resp = parse_cache_control("max-age=600, s-maxage=10")
        self.assertEqual(freshness_lifetime(resp, shared=False), 600)

    def test_shared_cache_stale_past_s_maxage_even_if_max_age_fresh(self):
        d = _fresh_decision("max-age=600, s-maxage=10", shared=True, age=30)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_private_cache_fresh_past_s_maxage(self):
        d = _fresh_decision("max-age=600, s-maxage=10", shared=False, age=30)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_s_maxage_alone_in_shared_cache(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("s-maxage=45"), shared=True), 45)

    def test_s_maxage_alone_in_private_cache_is_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("s-maxage=45"), shared=False), 0)


class StaleWhileRevalidateTests(unittest.TestCase):
    """C4: stale-while-revalidate window boundaries."""

    def test_serve_stale_at_window_edge(self):
        d = _fresh_decision("max-age=60, stale-while-revalidate=30", shared=True, age=90)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_swr_without_max_age_serves_stale_only_inside_window(self):
        d = _fresh_decision("stale-while-revalidate=30", shared=False, age=20)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_swr_does_not_make_response_fresh(self):
        d = _fresh_decision("max-age=60, stale-while-revalidate=30", shared=False, age=61)
        self.assertNotEqual(d.action, ACTION_STORE_FRESH)

    def test_swr_parsed_for_quoted_value(self):
        cc = parse_cache_control('stale-while-revalidate="15"')
        self.assertEqual(cc.stale_while_revalidate, 15)


class MalformedHeaderTests(unittest.TestCase):
    """C3: malformed freshness and age values are rejected without crashing."""

    def test_negative_max_age_is_invalid(self):
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.invalid)

    def test_negative_max_age_counts_as_stale(self):
        d = _fresh_decision("max-age=-5", shared=False, age=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_non_integer_max_age_is_invalid(self):
        for raw in ("1.5", "abc", "+5", "1e3", "0x10", "10s", "٣"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIn("max-age", cc.invalid)
                self.assertIsNone(cc.max_age)

    def test_missing_max_age_value_is_invalid(self):
        for header in ("max-age", "max-age=", 'max-age=""'):
            with self.subTest(header=header):
                self.assertIn("max-age", parse_cache_control(header).invalid)

    def test_unterminated_quote_is_invalid(self):
        self.assertIn("max-age", parse_cache_control('max-age="60').invalid)

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back_to_max_age(self):
        resp = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(resp, shared=True), 0)
        d = _fresh_decision("max-age=600, s-maxage=-1", shared=True, age=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        resp = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(resp, shared=False), 600)
        d = _fresh_decision("max-age=600, s-maxage=-1", shared=False, age=1)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_malformed_max_age_in_private_cache_is_stale(self):
        resp = parse_cache_control("max-age=x")
        self.assertEqual(freshness_lifetime(resp, shared=False), 0)

    def test_conflicting_duplicate_max_age_is_invalid(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.invalid)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_identical_duplicate_max_age_is_valid(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, frozenset())

    def test_malformed_swr_is_ignored_for_freshness(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=-3")
        self.assertIn("stale-while-revalidate", cc.invalid)
        d = _fresh_decision("max-age=60, stale-while-revalidate=-3", shared=False, age=70)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_request_max_age_forces_revalidate(self):
        d = _fresh_decision("max-age=60", shared=False, age=1, req_header="max-age=abc")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_age_header_is_rejected_and_stale(self):
        for raw in ("-1", "1.5", "abc"):
            with self.subTest(raw=raw):
                age = current_age(
                    age_header=raw, date=None, request_time=0.0, response_time=0.0, now=0.0
                )
                self.assertIsNone(age)
                d = _fresh_decision("max-age=60", shared=False, age=age)
                self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_conflicting_age_headers_are_invalid(self):
        age = current_age(
            age_header=["5", "9"], date=None, request_time=0.0, response_time=0.0, now=0.0
        )
        self.assertIsNone(age)

    def test_age_header_clamped_to_limit(self):
        age = current_age(
            age_header="99999999999999", date=None, request_time=0.0, response_time=0.0, now=0.0
        )
        self.assertEqual(age, float(DELTA_SECONDS_MAX))

    def test_garbage_input_never_raises(self):
        for raw in ("", ",,,", "=", "max-age==5", '"', '"""', "max-age=\"5", "\\", "a" * 10000):
            with self.subTest(raw=raw):
                parse_cache_control(raw)

    def test_non_string_header_item_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_cache_control([1])


if __name__ == "__main__":
    unittest.main()
