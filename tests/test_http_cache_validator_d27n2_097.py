import unittest

from repo_ready.http_cache_validator_d27n2_097 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
    parse_delta_seconds,
    parse_http_date,
)

T0 = 1_000_000.0  # request and response time
DATE = "Mon, 12 Jan 1970 13:46:40 GMT"  # 1_000_000 epoch seconds


def run(response, *, shared=True, request=None, elapsed=0.0, age=None, date=DATE):
    return decide(
        request=request,
        response=response,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        date=date,
        age=age,
    )


class TestParsing(unittest.TestCase):
    def test_none_header_gives_defaults(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)

    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=10, S-MAXAGE=20, No-Cache, NO-STORE, Must-Revalidate")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)

    def test_stale_while_revalidate_immutable_public_private(self):
        cc = parse_cache_control("stale-while-revalidate=30, IMMUTABLE, Public")
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)
        self.assertTrue(parse_cache_control("PRIVATE").private)

    def test_no_cache_field_argument_is_accepted(self):
        cc = parse_cache_control('no-cache="Set-Cookie", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_seconds(self):
        self.assertEqual(parse_cache_control('max-age="60"').max_age, 60)

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_unknown_directives_are_collected(self):
        self.assertIn("foo", parse_cache_control("foo=1, max-age=1").unknown)


class TestDeltaSeconds(unittest.TestCase):
    def test_digits_only(self):
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("86400"), 86400)

    def test_above_two_to_31_clamps(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("9" * 50), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_clamped_max_age_in_header(self):
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed_not_crash(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.max_age_malformed)

    def test_non_integer_values_are_malformed(self):
        for value in ["abc", "1.5", "+5", "", "1e3", "0x10", '"', '""', "5 6"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
                cc = parse_cache_control(f"max-age={value}")
                self.assertTrue(cc.max_age_malformed)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.max_age_malformed)
        self.assertTrue(parse_cache_control("s-maxage=").s_maxage_malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control(["max-age=1", "max-age=2"])
        self.assertTrue(cc.max_age_malformed)
        self.assertIsNone(cc.max_age)

    def test_parse_age_handles_bad_input(self):
        self.assertEqual(parse_age(None), (0, False))
        self.assertEqual(parse_age("-5"), (0, True))
        self.assertEqual(parse_age("x"), (0, True))
        self.assertEqual(parse_age("12"), (12, False))

    def test_malformed_age_header_revalidates_without_crash(self):
        d = run("max-age=100", age="-3")
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.reason, "malformed Age")

    def test_invalid_date_falls_back_to_response_time(self):
        self.assertIsNone(parse_http_date("not a date"))
        d = run("max-age=100", date="garbage", elapsed=10)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.current_age, 10)

    def test_malformed_max_age_is_stale(self):
        self.assertEqual(run("max-age=-1").action, ACTION_REVALIDATE)
        self.assertEqual(run("max-age=abc").freshness_lifetime, 0)

    def test_malformed_request_max_age_revalidates(self):
        d = run("max-age=100", request="max-age=-1")
        self.assertEqual(d.action, ACTION_REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_max_age_when_no_s_maxage(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_cache_malformed_s_maxage_does_not_fall_back(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_explicit_lifetime_is_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_wins_over_max_age(self):
        d = run("max-age=100, no-store")
        self.assertEqual(d.action, ACTION_BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_wins_over_fresh_response(self):
        d = run("max-age=100", request="no-store")
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_wins_in_private_cache_too(self):
        self.assertEqual(run("max-age=100, no-store", shared=False).action, ACTION_BYPASS)

    def test_no_store_wins_over_stale_while_revalidate(self):
        d = run("max-age=10, stale-while-revalidate=100, no-store", elapsed=20)
        self.assertEqual(d.action, ACTION_BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_within_window_serves_stale(self):
        d = run("max-age=10, stale-while-revalidate=30", elapsed=20)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_past_window_revalidates(self):
        d = run("max-age=10, stale-while-revalidate=30", elapsed=60)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_without_directive_stale_revalidates(self):
        self.assertEqual(run("max-age=10", elapsed=11).action, ACTION_REVALIDATE)

    def test_must_revalidate_disables_serve_stale(self):
        d = run("max-age=10, stale-while-revalidate=30, must-revalidate", elapsed=20)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_stale_while_revalidate_is_not_honored(self):
        d = run("max-age=10, stale-while-revalidate=-5", elapsed=12)
        self.assertEqual(d.action, ACTION_REVALIDATE)


class TestSharedVersusPrivate(unittest.TestCase):
    def test_s_maxage_makes_shared_fresh_when_max_age_is_stale(self):
        header = "max-age=10, s-maxage=100"
        self.assertEqual(run(header, shared=True, elapsed=50).action, ACTION_STORE_FRESH)
        self.assertEqual(run(header, shared=False, elapsed=50).action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_stales_shared_but_not_private(self):
        header = "max-age=100, s-maxage=oops"
        self.assertEqual(run(header, shared=True, elapsed=5).action, ACTION_REVALIDATE)
        self.assertEqual(run(header, shared=False, elapsed=5).action, ACTION_STORE_FRESH)

    def test_private_response_bypassed_by_shared_cache_only(self):
        self.assertEqual(run("private, max-age=100", shared=True).action, ACTION_BYPASS)
        self.assertEqual(run("private, max-age=100", shared=False).action, ACTION_STORE_FRESH)


class TestDecisionsAndAge(unittest.TestCase):
    def test_fresh_within_lifetime(self):
        d = run("max-age=60", elapsed=59)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_exactly_at_lifetime_is_stale(self):
        self.assertEqual(run("max-age=60", elapsed=60).action, ACTION_REVALIDATE)

    def test_response_no_cache_always_revalidates(self):
        self.assertEqual(run("max-age=60, no-cache").action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates(self):
        self.assertEqual(run("max-age=60", request="no-cache").action, ACTION_REVALIDATE)

    def test_request_max_age_zero_revalidates(self):
        self.assertEqual(run("max-age=60", request="max-age=0", elapsed=1).action, ACTION_REVALIDATE)

    def test_request_max_age_accepts_younger_response(self):
        self.assertEqual(run("max-age=60", request="max-age=30", elapsed=10).action, ACTION_STORE_FRESH)

    def test_age_header_counts_toward_current_age(self):
        d = run("max-age=60", age="50")
        self.assertEqual(d.current_age, 50)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(run("max-age=60", age="61").action, ACTION_REVALIDATE)

    def test_current_age_formula(self):
        # Date 10s before response; 2s request delay; age header 5; 3s resident.
        age = current_age(
            age_value=5,
            date_value=T0 - 10,
            request_time=T0 - 2,
            response_time=T0,
            now=T0 + 3,
        )
        # apparent=10, corrected_age_value=5+2=7 -> initial=10, +resident 3 = 13
        self.assertEqual(age, 13)

    def test_decision_is_deterministic(self):
        self.assertEqual(run("max-age=10, stale-while-revalidate=5", elapsed=12),
                         run("max-age=10, stale-while-revalidate=5", elapsed=12))


if __name__ == "__main__":
    unittest.main()
