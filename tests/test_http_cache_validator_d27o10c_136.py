import unittest

from repo_ready.http_cache_validator_d27o10c_136 import (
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


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=30, S-Maxage=40, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.s_maxage, 40)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(cc.stale_while_revalidate, 5)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)

    def test_private_and_public_parsed(self) -> None:
        self.assertTrue(parse_cache_control("Private").private)
        self.assertFalse(parse_cache_control("Private").public)
        self.assertTrue(parse_cache_control("public").public)
        self.assertFalse(parse_cache_control("public").private)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_quoted_string_with_comma_not_split(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=7')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.unknown, ())

    def test_absent_and_empty_values(self) -> None:
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(parse_cache_control("").malformed, frozenset())

    def test_unknown_directive_kept_not_fatal(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=3")
        self.assertEqual(cc.unknown, ("x-custom",))
        self.assertEqual(cc.max_age, 3)


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("86400"), 86400)

    def test_quoted_digits(self) -> None:
        self.assertEqual(parse_delta_seconds('"42"'), 42)

    def test_above_two_to_31_counts_as_two_to_31(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), MAX_DELTA_SECONDS)

    def test_exactly_two_to_31_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_large_max_age_capped_in_directive(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5000000000").max_age, 2**31)

    def test_negative_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds('"-1"'))

    def test_non_digit_is_malformed(self) -> None:
        for bad in ("1.5", "+5", "abc", "", '""', "12s", "0x10", " ", "\u0661"):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))

    def test_none_and_bool_are_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(True))


class TestMalformedAgeDirectives(unittest.TestCase):
    def test_negative_max_age_flagged_and_no_value(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_flagged(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_max_age_without_value_flagged(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(parse_cache_control("max-age=").malformed, frozenset({"max-age"}))

    def test_malformed_s_maxage_flagged(self) -> None:
        cc = parse_cache_control("s-maxage=abc")
        self.assertIn("s-maxage", cc.malformed)

    def test_malformed_stale_while_revalidate_flagged(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=-5")
        self.assertIn("stale-while-revalidate", cc.malformed)
        self.assertIsNone(cc.stale_while_revalidate)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicate_max_age_is_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_max_age_is_stale_not_crash(self) -> None:
        d = decide_cache_action("max-age=-1", shared=False, age=0)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_request_max_age_limits_to_zero(self) -> None:
        d = decide_cache_action("max-age=100", request_cache_control="max-age=x", age=0)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_age_header_counts_as_max(self) -> None:
        now = 1000.0
        age = current_age(
            response_time=now, request_time=now, now=now, age_header="-3"
        )
        self.assertEqual(age, 2**31)
        d = decide_cache_action("max-age=60", age=age)
        self.assertEqual(d.action, REVALIDATE)


class TestSMaxageOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_shared_s_maxage_zero_overrides_max_age(self) -> None:
        cc = parse_cache_control("max-age=500, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_in_shared_is_stale_no_fallback(self) -> None:
        cc = parse_cache_control("max-age=500, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        d = decide_cache_action("max-age=500, s-maxage=-1", shared=True, age=1)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_s_maxage_in_private_ignored(self) -> None:
        cc = parse_cache_control("max-age=500, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 500)
        d = decide_cache_action("max-age=500, s-maxage=-1", shared=False, age=1)
        self.assertEqual(d.action, STORE_FRESH)

    def test_s_maxage_decides_fresh_in_shared_only(self) -> None:
        header = "max-age=5, s-maxage=50"
        self.assertEqual(decide_cache_action(header, shared=True, age=20).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, shared=False, age=20).action, REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_max_age(self) -> None:
        d = decide_cache_action("max-age=3600, no-store", shared=False, age=0)
        self.assertEqual(d.action, BYPASS)

    def test_response_no_store_beats_s_maxage_in_shared(self) -> None:
        d = decide_cache_action("s-maxage=3600, no-store", shared=True, age=0)
        self.assertEqual(d.action, BYPASS)

    def test_request_no_store_beats_fresh_response(self) -> None:
        d = decide_cache_action(
            "max-age=3600", request_cache_control="no-store", shared=False, age=0
        )
        self.assertEqual(d.action, BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        d = decide_cache_action(
            "max-age=1, stale-while-revalidate=99, no-store", shared=False, age=2
        )
        self.assertEqual(d.action, BYPASS)

    def test_private_response_bypassed_by_shared_cache(self) -> None:
        d = decide_cache_action("max-age=60, private", shared=True, age=0)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(decide_cache_action("max-age=60, private", shared=False, age=0).action, STORE_FRESH)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_within_window_serves_stale(self) -> None:
        d = decide_cache_action("max-age=10, stale-while-revalidate=30", shared=False, age=20)
        self.assertEqual(d.action, SERVE_STALE)

    def test_window_upper_bound_is_exclusive(self) -> None:
        d = decide_cache_action("max-age=10, stale-while-revalidate=30", shared=False, age=40)
        self.assertEqual(d.action, REVALIDATE)

    def test_window_lower_bound_is_stale(self) -> None:
        d = decide_cache_action("max-age=10, stale-while-revalidate=30", shared=False, age=10)
        self.assertEqual(d.action, SERVE_STALE)

    def test_fresh_inside_window_is_store_fresh(self) -> None:
        d = decide_cache_action("max-age=10, stale-while-revalidate=30", shared=False, age=5)
        self.assertEqual(d.action, STORE_FRESH)

    def test_must_revalidate_disables_window(self) -> None:
        d = decide_cache_action(
            "max-age=10, stale-while-revalidate=30, must-revalidate", shared=False, age=20
        )
        self.assertEqual(d.action, REVALIDATE)

    def test_no_cache_disables_window(self) -> None:
        d = decide_cache_action("max-age=10, stale-while-revalidate=30, no-cache", shared=False, age=20)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_swr_grants_no_window(self) -> None:
        d = decide_cache_action("max-age=10, stale-while-revalidate=x", shared=False, age=11)
        self.assertEqual(d.action, REVALIDATE)

    def test_shared_s_maxage_window(self) -> None:
        d = decide_cache_action("s-maxage=10, stale-while-revalidate=30", shared=True, age=25)
        self.assertEqual(d.action, SERVE_STALE)


class TestCurrentAge(unittest.TestCase):
    def test_age_grows_with_residence_time(self) -> None:
        age = current_age(response_time=100.0, request_time=100.0, now=130.0, date_value=100.0)
        self.assertEqual(age, 30.0)

    def test_age_header_counts_toward_age(self) -> None:
        age = current_age(
            response_time=100.0, request_time=100.0, now=100.0, date_value=100.0, age_header="25"
        )
        self.assertEqual(age, 25.0)

    def test_apparent_age_from_old_date(self) -> None:
        age = current_age(response_time=100.0, request_time=100.0, now=100.0, date_value=40.0)
        self.assertEqual(age, 60.0)

    def test_response_delay_added_to_age_header(self) -> None:
        age = current_age(
            response_time=105.0, request_time=100.0, now=105.0, date_value=105.0, age_header="2"
        )
        self.assertEqual(age, 7.0)


class TestDecisions(unittest.TestCase):
    def test_fresh_store(self) -> None:
        d = decide_cache_action("max-age=60", shared=True, age=59)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", shared=True, age=60).action, REVALIDATE)

    def test_no_cache_always_revalidates(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60, no-cache", shared=True, age=0).action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60", request_cache_control="No-Cache", shared=True, age=0).action,
            REVALIDATE,
        )

    def test_request_max_age_limits_freshness(self) -> None:
        d = decide_cache_action("max-age=60", request_cache_control="max-age=5", shared=True, age=10)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 5)

    def test_immutable_fresh_is_store_fresh(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=31536000, immutable", shared=True, age=1000).action, STORE_FRESH
        )

    def test_no_directives_revalidates(self) -> None:
        self.assertEqual(decide_cache_action(None, shared=True, age=0).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=10, stale-while-revalidate=10", None)
        first = decide_cache_action(args[0], request_cache_control=args[1], shared=False, age=15)
        second = decide_cache_action(args[0], request_cache_control=args[1], shared=False, age=15)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
