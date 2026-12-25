import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d25o4_174 import (
    AGE_LIMIT,
    current_age,
    decide,
    freshness_lifetime,
    parse_age_value,
    parse_cache_control,
    parse_request_cache_control,
)

T0 = 1_000_000.0  # request and response time (epoch seconds)


def _date(t: float) -> str:
    return formatdate(t, usegmt=True)


def _decide(resp_cc, *, shared=True, age=0.0, req_cc=None, extra=None):
    headers = {"Date": _date(T0)}
    if resp_cc is not None:
        headers["Cache-Control"] = resp_cc
    if extra:
        headers.update(extra)
    return decide(
        request_headers={"Cache-Control": req_cc} if req_cc is not None else {},
        response_headers=headers,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + age,
    )


class TestParsing(unittest.TestCase):
    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, Immutable, PRIVATE, Public, Must-Revalidate")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.has("MAX-AGE"))
        self.assertEqual(cc.malformed, frozenset())

    def test_request_directives_parse_max_age_and_no_cache(self):
        cc = parse_request_cache_control("Max-Age=0, No-Cache")
        self.assertEqual(cc.max_age, 0)
        self.assertTrue(cc.no_cache)

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_quoted_age_values_are_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_quoted_string_with_comma_is_one_value(self):
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)

    def test_empty_and_none_inputs(self):
        for value in (None, "", "   ", [], ",,"):
            cc = parse_cache_control(value)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)
            self.assertEqual(cc.malformed, frozenset())

    def test_age_above_limit_is_clamped_to_2_pow_31(self):
        self.assertEqual(parse_age_value("2147483648"), AGE_LIMIT)
        self.assertEqual(parse_age_value("99999999999999999999999"), AGE_LIMIT)
        self.assertEqual(parse_cache_control("max-age=5000000000").max_age, AGE_LIMIT)
        self.assertEqual(parse_age_value("2147483647"), 2147483647)

    def test_leading_zeros_are_digits(self):
        self.assertEqual(parse_age_value("000042"), 42)
        self.assertEqual(parse_age_value("0"), 0)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed_not_crash(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("max-age=1.5", "max-age=abc", "max-age=1e3", "max-age=0x10", 'max-age="5', 'max-age=""', "max-age= +5", "max-age=٣"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(raw)
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertIn("max-age", cc.malformed)
        self.assertIn("s-maxage", cc.malformed)

    def test_conflicting_repeated_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_repeated_max_age_is_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_unbalanced_quote_does_not_crash(self):
        cc = parse_cache_control('private="unterminated, max-age=5')
        self.assertIsNone(cc.max_age)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_max_age_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_age_header_forces_revalidation(self):
        out = _decide("max-age=100", extra={"Age": "-3"})
        self.assertEqual(out.action, "revalidate")
        self.assertEqual(out.reason, "malformed Age header")

    def test_malformed_request_max_age_forces_revalidation(self):
        out = _decide("max-age=100", req_cc="max-age=oops")
        self.assertEqual(out.action, "revalidate")

    def test_current_age_with_no_headers_is_zero(self):
        self.assertEqual(current_age(request_time=T0, response_time=T0, now=T0), 0.0)

    def test_current_age_never_negative_on_clock_skew(self):
        self.assertEqual(current_age(request_time=T0, response_time=T0, now=T0 - 50), 0.0)

    def test_unparseable_date_is_ignored(self):
        out = decide(
            response_headers={"Date": "not a date", "Cache-Control": "max-age=10"},
            shared=False, request_time=T0, response_time=T0, now=T0 + 1,
        )
        self.assertEqual(out.action, "store_fresh")


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_no_freshness_directive_gives_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_age_limit_applies_to_lifetime(self):
        cc = parse_cache_control("max-age=99999999999")
        self.assertEqual(freshness_lifetime(cc, shared=False), AGE_LIMIT)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_adds_to_resident_time(self):
        age = current_age(request_time=T0, response_time=T0, now=T0 + 10, date_value=T0, age_value=5)
        self.assertEqual(age, 15.0)

    def test_apparent_age_from_date_when_larger(self):
        age = current_age(request_time=T0 + 20, response_time=T0 + 20, now=T0 + 20, date_value=T0, age_value=3)
        self.assertEqual(age, 20.0)

    def test_response_delay_is_counted(self):
        age = current_age(request_time=T0, response_time=T0 + 2, now=T0 + 2, date_value=T0 + 2, age_value=1)
        self.assertEqual(age, 3.0)


class TestDecisionEngine(unittest.TestCase):
    def test_fresh_response_is_store_fresh(self):
        out = _decide("max-age=60", shared=False, age=30)
        self.assertEqual(out.action, "store_fresh")
        self.assertEqual(out.freshness_lifetime, 60)
        self.assertEqual(out.current_age, 30.0)

    def test_expired_response_revalidates(self):
        self.assertEqual(_decide("max-age=60", age=60).action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self):
        out = _decide("max-age=10, s-maxage=300", shared=True, age=100)
        self.assertEqual(out.action, "store_fresh")
        self.assertEqual(out.freshness_lifetime, 300)

    def test_s_maxage_ignored_in_private_cache(self):
        out = _decide("max-age=10, s-maxage=300", shared=False, age=100)
        self.assertEqual(out.action, "revalidate")
        self.assertEqual(out.freshness_lifetime, 10)

    def test_malformed_s_maxage_is_stale_in_shared_cache_even_with_max_age(self):
        out = _decide("max-age=600, s-maxage=oops", shared=True, age=1)
        self.assertEqual(out.action, "revalidate")
        self.assertEqual(out.freshness_lifetime, 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        out = _decide("max-age=600, s-maxage=oops", shared=False, age=1)
        self.assertEqual(out.action, "store_fresh")

    def test_no_store_in_response_bypasses(self):
        out = _decide("max-age=60, no-store", shared=False, age=0)
        self.assertEqual(out.action, "bypass")
        self.assertEqual(out.reason, "response no-store")

    def test_no_store_takes_precedence_over_fresh_lifetime(self):
        out = _decide("max-age=6000, s-maxage=6000, no-store", shared=True, age=0)
        self.assertEqual(out.action, "bypass")

    def test_no_store_in_request_bypasses_even_with_fresh_response(self):
        out = _decide("max-age=60", req_cc="no-store", age=1)
        self.assertEqual(out.action, "bypass")
        self.assertEqual(out.reason, "request no-store")

    def test_no_store_precedes_stale_while_revalidate(self):
        out = _decide("max-age=10, stale-while-revalidate=100, no-store", shared=False, age=20)
        self.assertEqual(out.action, "bypass")

    def test_no_store_precedes_request_no_cache(self):
        out = _decide("max-age=60, no-store", req_cc="no-cache", age=1)
        self.assertEqual(out.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self):
        self.assertEqual(_decide("max-age=60, private", shared=True, age=1).action, "bypass")
        self.assertEqual(_decide("max-age=60, private", shared=False, age=1).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale_inside_window(self):
        out = _decide("max-age=10, stale-while-revalidate=30", shared=False, age=35)
        self.assertEqual(out.action, "serve_stale")
        self.assertEqual(out.reason, "stale within stale-while-revalidate")

    def test_stale_while_revalidate_window_boundary(self):
        self.assertEqual(_decide("max-age=10, stale-while-revalidate=30", age=40).action, "serve_stale")
        self.assertEqual(_decide("max-age=10, stale-while-revalidate=30", age=41).action, "revalidate")

    def test_stale_while_revalidate_zero_window_does_not_serve_stale(self):
        self.assertEqual(_decide("max-age=10, stale-while-revalidate=0", age=10).action, "serve_stale")
        self.assertEqual(_decide("max-age=10, stale-while-revalidate=0", age=11).action, "revalidate")

    def test_malformed_stale_while_revalidate_grants_no_window(self):
        out = _decide("max-age=10, stale-while-revalidate=-4", age=11)
        self.assertEqual(out.action, "revalidate")
        self.assertIn("stale-while-revalidate", parse_cache_control("max-age=10, stale-while-revalidate=-4").malformed)

    def test_must_revalidate_blocks_stale_while_revalidate(self):
        out = _decide("max-age=10, stale-while-revalidate=30, must-revalidate", age=15)
        self.assertEqual(out.action, "revalidate")

    def test_response_no_cache_always_revalidates(self):
        self.assertEqual(_decide("max-age=60, no-cache", age=1).action, "revalidate")

    def test_request_no_cache_revalidates_fresh_response(self):
        self.assertEqual(_decide("max-age=60", req_cc="no-cache", age=1).action, "revalidate")

    def test_immutable_fresh_response_survives_request_no_cache(self):
        self.assertEqual(_decide("max-age=60, immutable", req_cc="no-cache", age=1).action, "store_fresh")

    def test_immutable_stale_response_still_revalidates_on_request_no_cache(self):
        self.assertEqual(_decide("max-age=60, immutable", req_cc="no-cache", age=61).action, "revalidate")

    def test_request_max_age_limits_current_age(self):
        self.assertEqual(_decide("max-age=600", req_cc="max-age=5", age=10).action, "revalidate")
        self.assertEqual(_decide("max-age=600", req_cc="max-age=5", age=3).action, "store_fresh")

    def test_request_max_age_zero_forces_revalidation(self):
        self.assertEqual(_decide("max-age=600", req_cc="max-age=0", age=1).action, "revalidate")

    def test_no_freshness_info_revalidates(self):
        out = _decide(None)
        self.assertEqual(out.action, "revalidate")
        self.assertEqual(out.freshness_lifetime, 0)

    def test_decision_is_deterministic(self):
        first = _decide("max-age=10, stale-while-revalidate=30", age=25)
        second = _decide("max-age=10, stale-while-revalidate=30", age=25)
        self.assertEqual(first, second)

    def test_age_header_counts_toward_current_age(self):
        out = _decide("max-age=10", extra={"Age": "9"}, age=2)
        self.assertEqual(out.action, "revalidate")
        self.assertEqual(out.current_age, 11.0)

    def test_header_lookup_is_case_insensitive(self):
        out = decide(
            request_headers={"cache-control": "no-store"},
            response_headers={"cache-control": "max-age=60"},
            shared=False, request_time=T0, response_time=T0, now=T0,
        )
        self.assertEqual(out.action, "bypass")


if __name__ == "__main__":
    unittest.main()
