import unittest

from repo_ready.http_cache_validator_d27o9b_111 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

RESP = parse_cache_control
EMPTY = parse_cache_control(None)


def decide(resp_header, *, shared, age, req_header=None):
    return decide_action(
        RESP(resp_header),
        RESP(req_header),
        shared=shared,
        age=age,
    )


class TestParsing(unittest.TestCase):
    def test_directives_are_case_insensitive(self):
        cc = RESP("MAX-AGE=60, S-Maxage=30, No-Cache, NO-STORE, Stale-While-Revalidate=5, IMMUTABLE, Private, Public, Must-Revalidate")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertEqual(cc.stale_while_revalidate, 5)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, frozenset())

    def test_empty_and_none_headers(self):
        self.assertEqual(RESP(None), EMPTY)
        self.assertEqual(RESP(""), EMPTY)
        self.assertEqual(RESP(" , ,"), EMPTY)

    def test_unknown_directives_ignored(self):
        cc = RESP("foo=bar, max-age=10, extension")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_no_cache_field_list_with_comma_in_quotes(self):
        cc = RESP('no-cache="Set-Cookie, X-Token", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("set-cookie", "x-token"))
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_value_accepted(self):
        self.assertEqual(RESP('max-age="120"').max_age, 120)

    def test_non_string_header_rejected_with_type_error(self):
        with self.assertRaises(TypeError):
            RESP(123)  # type: ignore[arg-type]


class TestDeltaSeconds(unittest.TestCase):
    def test_clamp_to_two_to_the_31(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), 2**31)
        self.assertEqual(RESP("max-age=4294967296").max_age, 2**31)

    def test_exactly_two_to_the_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_zero_is_valid(self):
        self.assertEqual(RESP("max-age=0").max_age, 0)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = RESP("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for value in ("1.5", "abc", "+5", "1e3", "6 0", '""', '"-3"', "0x10"):
            with self.subTest(value=value):
                cc = RESP(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self):
        cc = RESP("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_malformed_max_age_gives_zero_lifetime_and_stale(self):
        cc = RESP("max-age=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide_action(cc, EMPTY, shared=False, age=0).action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back(self):
        cc = RESP("s-maxage=-1, max-age=100")
        self.assertIn("s-maxage", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(decide_action(cc, EMPTY, shared=True, age=1).action, ACTION_REVALIDATE)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = RESP("s-maxage=bogus, max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)
        self.assertEqual(decide_action(cc, EMPTY, shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = RESP("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_agreeing_duplicate_max_age_is_valid(self):
        cc = RESP("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_stale_while_revalidate_not_honoured(self):
        cc = RESP("max-age=10, stale-while-revalidate=-1")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIn("stale-while-revalidate", cc.malformed)
        self.assertEqual(decide_action(cc, EMPTY, shared=False, age=12).action, ACTION_REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self):
        action = decide(
            "max-age=100", shared=False, age=1, req_header="max-age=-1"
        ).action
        self.assertEqual(action, ACTION_REVALIDATE)

    def test_malformed_age_header_is_rejected_not_crashing(self):
        for value in ("-1", "x", "", None, "1.0"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        age = current_age(request_time=0, response_time=0, now=5, age_value=parse_delta_seconds("-7"))
        self.assertEqual(age, 5)

    def test_garbage_header_does_not_crash(self):
        cc = RESP('"", =, ==5, max-age="')
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)


class TestSharedVersusPrivate(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = RESP("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(decide_action(cc, EMPTY, shared=True, age=50).action, ACTION_STORE_FRESH)

    def test_s_maxage_ignored_by_private_cache(self):
        cc = RESP("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide_action(cc, EMPTY, shared=False, age=50).action, ACTION_REVALIDATE)

    def test_private_response_bypasses_shared_cache_only(self):
        self.assertEqual(decide("private, max-age=60", shared=True, age=0).action, ACTION_BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False, age=0).action, ACTION_STORE_FRESH)

    def test_shared_cache_uses_max_age_without_s_maxage(self):
        self.assertEqual(freshness_lifetime(RESP("max-age=7"), shared=True), 7)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_max_age(self):
        d = decide("no-store, max-age=600", shared=False, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_beats_fresh_response(self):
        d = decide("max-age=600", shared=True, age=0, req_header="no-store")
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self):
        d = decide("no-store, max-age=1, stale-while-revalidate=100", shared=True, age=5)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self):
        d = decide("no-store, no-cache", shared=False, age=0)
        self.assertEqual(d.action, ACTION_BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_serve_stale_within_window(self):
        d = decide("max-age=10, stale-while-revalidate=30", shared=False, age=35)
        self.assertEqual(d.action, ACTION_SERVE_STALE)
        self.assertEqual(d.freshness_lifetime, 10)

    def test_window_boundary_inclusive(self):
        d = decide("max-age=10, stale-while-revalidate=30", shared=False, age=40)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_revalidate_beyond_window(self):
        d = decide("max-age=10, stale-while-revalidate=30", shared=False, age=41)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_serve_stale(self):
        d = decide("max-age=10, stale-while-revalidate=30, must-revalidate", shared=False, age=20)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_no_swr_means_revalidate_when_stale(self):
        self.assertEqual(decide("max-age=10", shared=False, age=11).action, ACTION_REVALIDATE)


class TestDecisions(unittest.TestCase):
    def test_fresh_boundary_is_exclusive(self):
        self.assertEqual(decide("max-age=10", shared=False, age=9.5).action, ACTION_STORE_FRESH)
        self.assertEqual(decide("max-age=10", shared=False, age=10).action, ACTION_REVALIDATE)

    def test_no_cache_forces_revalidation_even_when_fresh(self):
        self.assertEqual(decide("no-cache, max-age=600", shared=False, age=0).action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=600", shared=False, age=0, req_header="no-cache").action, ACTION_REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self):
        self.assertEqual(decide("max-age=600", shared=False, age=20, req_header="max-age=10").action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=600", shared=False, age=5, req_header="max-age=10").action, ACTION_STORE_FRESH)

    def test_immutable_does_not_change_action(self):
        self.assertEqual(decide("immutable, max-age=600", shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_no_directives_is_revalidate(self):
        self.assertEqual(decide(None, shared=True, age=0).action, ACTION_REVALIDATE)

    def test_decisions_are_deterministic(self):
        a = decide("max-age=10, stale-while-revalidate=5", shared=True, age=12)
        b = decide("max-age=10, stale-while-revalidate=5", shared=True, age=12)
        self.assertEqual(a, b)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self):
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_age_header_counted(self):
        self.assertEqual(current_age(request_time=100, response_time=100, now=130, age_value=50), 80)

    def test_apparent_age_from_date_dominates(self):
        # Date is 100s before response arrival: apparent age 100 > Age 10.
        self.assertEqual(
            current_age(request_time=200, response_time=200, now=200, age_value=10, date_value=100),
            100,
        )

    def test_response_delay_added_to_age(self):
        self.assertEqual(current_age(request_time=0, response_time=4, now=4, age_value=6), 10)

    def test_clock_skew_never_negative(self):
        self.assertEqual(current_age(request_time=10, response_time=10, now=5), 0)


if __name__ == "__main__":
    unittest.main()
