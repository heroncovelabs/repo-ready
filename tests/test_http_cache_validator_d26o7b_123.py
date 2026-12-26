import unittest

from repo_ready.http_cache_validator_d26o7b_123 import (
    MAX_DELTA_SECONDS,
    current_age,
    evaluate_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def _decide(response, *, shared=True, request=None, age=None, date=None,
            request_time=1000.0, response_time=1000.0, now=1000.0):
    return evaluate_cache_action(
        response_cache_control=response,
        request_cache_control=request,
        shared=shared,
        response_time=response_time,
        request_time=request_time,
        now=now,
        date=date,
        age=age,
    )


class TestParsing(unittest.TestCase):
    def test_max_age_parsed(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Cache, NO-STORE, Stale-While-Revalidate=9")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.stale_while_revalidate, 9)

    def test_immutable_private_public_parsed(self):
        cc = parse_cache_control("immutable, private")
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)
        self.assertTrue(parse_cache_control("PUBLIC").public)

    def test_multiple_header_values_combined(self):
        cc = parse_cache_control(["max-age=10", "no-cache"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache)

    def test_quoted_delta_seconds_accepted(self):
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_quoted_field_list_does_not_split_directives(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=4')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 4)

    def test_absent_header_is_empty(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directives_kept_but_ignored(self):
        cc = parse_cache_control("must-revalidate, max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertIn(("must-revalidate", None), cc.directives)


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_digits(self):
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("0042"), 42)

    def test_value_above_2_31_clamped(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("99999999999999999999999"), MAX_DELTA_SECONDS)

    def test_exactly_2_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_huge_digit_string_does_not_crash(self):
        self.assertEqual(parse_delta_seconds("9" * 5000), MAX_DELTA_SECONDS)

    def test_max_age_above_limit_clamped_in_header(self):
        cc = parse_cache_control("max-age=4294967296")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)
        self.assertEqual(cc.malformed, frozenset())


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("1.5", "abc", "+5", "5s", "", '"', '"5', "5 5", "0x10"):
            with self.subTest(raw=raw):
                cc = parse_cache_control("max-age=" + raw)
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_non_ascii_digits_are_malformed(self):
        self.assertIsNone(parse_delta_seconds("\u0665"))

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_duplicates_are_fine(self):
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_never_raises_in_decision(self):
        decision = _decide("max-age=-3, s-maxage=x, stale-while-revalidate=-1")
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_age_header_is_stale_not_crash(self):
        for raw in ("-5", "soon", "1.0"):
            with self.subTest(raw=raw):
                decision = _decide("max-age=100", age=raw)
                self.assertEqual(decision.action, "revalidate")
                self.assertGreaterEqual(decision.current_age, MAX_DELTA_SECONDS)

    def test_conflicting_age_headers_are_stale(self):
        decision = _decide("max-age=100", age=["5", "6"])
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_request_max_age_forces_revalidation(self):
        decision = _decide("max-age=100", request="max-age=-1")
        self.assertEqual(decision.action, "revalidate")


class TestSMaxAgeOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage(self):
        self.assertEqual(
            freshness_lifetime(parse_cache_control("max-age=10, s-maxage=100"), shared=True),
            100,
        )

    def test_private_cache_ignores_s_maxage(self):
        self.assertEqual(
            freshness_lifetime(parse_cache_control("max-age=10, s-maxage=100"), shared=False),
            10,
        )

    def test_private_cache_ignores_malformed_s_maxage(self):
        self.assertEqual(
            freshness_lifetime(parse_cache_control("max-age=10, s-maxage=bad"), shared=False),
            10,
        )

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        decision = _decide("max-age=600, s-maxage=-1", shared=True, age="1")
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_fresh_in_shared_cache(self):
        decision = _decide("max-age=1, s-maxage=50", shared=True, age="10")
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 50)

    def test_s_maxage_expired_in_shared_cache_even_if_max_age_fresh(self):
        decision = _decide("max-age=100, s-maxage=5", shared=True, age="10")
        self.assertEqual(decision.action, "revalidate")

    def test_private_cache_uses_max_age_when_s_maxage_expired(self):
        decision = _decide("max-age=100, s-maxage=5", shared=False, age="10")
        self.assertEqual(decision.action, "store_fresh")

    def test_malformed_max_age_in_private_cache_is_stale(self):
        self.assertEqual(
            freshness_lifetime(parse_cache_control("max-age=x"), shared=False), 0
        )


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self):
        decision = _decide("no-store, max-age=100", shared=False)
        self.assertEqual(decision.action, "bypass")

    def test_request_no_store_bypasses_even_when_fresh(self):
        decision = _decide("max-age=100", request="no-store", shared=False)
        self.assertEqual(decision.action, "bypass")

    def test_no_store_beats_stale_while_revalidate(self):
        decision = _decide("no-store, max-age=0, stale-while-revalidate=60", age="5")
        self.assertEqual(decision.action, "bypass")

    def test_no_store_beats_no_cache(self):
        self.assertEqual(_decide("no-store, no-cache").action, "bypass")

    def test_no_store_beats_malformed_directives(self):
        self.assertEqual(_decide("no-store, max-age=-1").action, "bypass")

    def test_private_response_bypassed_in_shared_cache(self):
        decision = _decide("private, max-age=100", shared=True)
        self.assertEqual(decision.action, "bypass")

    def test_private_response_allowed_in_private_cache(self):
        decision = _decide("private, max-age=100", shared=False)
        self.assertEqual(decision.action, "store_fresh")


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_serves_stale(self):
        decision = _decide("max-age=10, stale-while-revalidate=30", age="15", shared=False)
        self.assertEqual(decision.action, "serve_stale")

    def test_stale_window_boundary_inclusive(self):
        decision = _decide("max-age=10, stale-while-revalidate=30", age="40", shared=False)
        self.assertEqual(decision.action, "serve_stale")

    def test_stale_past_window_revalidates(self):
        decision = _decide("max-age=10, stale-while-revalidate=30", age="41", shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_no_window_revalidates_when_stale(self):
        decision = _decide("max-age=10", age="15", shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_swr_ignored(self):
        decision = _decide("max-age=10, stale-while-revalidate=abc", age="15", shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_swr_window_measured_from_lifetime_end_in_shared_cache(self):
        decision = _decide("s-maxage=10, max-age=1000, stale-while-revalidate=5", age="12")
        self.assertEqual(decision.action, "serve_stale")

    def test_fresh_response_is_not_served_as_stale(self):
        decision = _decide("max-age=10, stale-while-revalidate=30", age="5", shared=False)
        self.assertEqual(decision.action, "store_fresh")


class TestRevalidationAndAge(unittest.TestCase):
    def test_no_cache_revalidates_even_when_fresh(self):
        self.assertEqual(_decide("no-cache, max-age=100", shared=False).action, "revalidate")

    def test_request_no_cache_revalidates(self):
        self.assertEqual(
            _decide("max-age=100", request="no-cache", shared=False).action, "revalidate"
        )

    def test_request_max_age_exceeded_revalidates(self):
        decision = _decide("max-age=100", request="max-age=5", age="10", shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_request_max_age_satisfied_is_fresh(self):
        decision = _decide("max-age=100", request="max-age=50", age="10", shared=False)
        self.assertEqual(decision.action, "store_fresh")

    def test_zero_lifetime_is_stale(self):
        self.assertEqual(_decide("max-age=0", shared=False).action, "revalidate")

    def test_no_freshness_info_is_stale(self):
        self.assertEqual(_decide(None, shared=False).action, "revalidate")

    def test_age_equal_to_lifetime_is_stale(self):
        self.assertEqual(_decide("max-age=10", age="10", shared=False).action, "revalidate")

    def test_current_age_includes_age_header_and_residence(self):
        age = current_age(response_time=100, request_time=100, now=130, age="20")
        self.assertEqual(age, 50)

    def test_current_age_uses_apparent_age_from_date(self):
        age = current_age(response_time=100, request_time=100, now=100, date=70)
        self.assertEqual(age, 30)

    def test_clock_skew_never_negative_apparent_age(self):
        age = current_age(response_time=100, request_time=100, now=100, date=150)
        self.assertEqual(age, 0)

    def test_decision_reports_age_and_lifetime(self):
        decision = _decide("max-age=60", age="7", shared=False)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 7)


if __name__ == "__main__":
    unittest.main()
