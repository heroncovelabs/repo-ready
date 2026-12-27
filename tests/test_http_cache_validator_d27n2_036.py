import math
import unittest

from repo_ready.http_cache_validator_d27n2_036 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    cache_action,
    current_age,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseDirectivesTests(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertFalse(cc.malformed)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-Age=30, S-MAXAGE=40, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.s_maxage, 40)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_quoted_delta_value_accepted(self) -> None:
        cc = parse_cache_control('Max-Age="15"')
        self.assertEqual(cc.max_age, 15)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_private_public_parsed(self) -> None:
        cc = parse_cache_control("immutable")
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.private)
        self.assertFalse(cc.public)
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertTrue(parse_cache_control("Public").public)

    def test_qualified_private_and_no_cache_detected(self) -> None:
        cc = parse_cache_control('private="Set-Cookie", no-cache="Authorization"')
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)

    def test_quoted_comma_does_not_split(self) -> None:
        cc = parse_cache_control('no-cache="a,max-age=5", max-age=9')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 9)
        self.assertNotIn("max-age", cc.malformed)

    def test_repeated_headers_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_none_and_empty_are_empty_directives(self) -> None:
        for value in (None, "", " , "):
            cc = parse_cache_control(value)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.malformed)

    def test_unknown_directive_recorded_not_applied(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5")
        self.assertIn("x-custom", cc.unknown)
        self.assertEqual(cc.max_age, 5)


class DeltaSecondsTests(unittest.TestCase):
    def test_plain_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("86400"), 86400)

    def test_quoted_digits_accepted(self) -> None:
        self.assertEqual(parse_delta_seconds('"120"'), 120)

    def test_value_above_2_31_clamps(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)
        self.assertEqual(parse_delta_seconds("9" * 500), MAX_DELTA_SECONDS)

    def test_value_below_cap_unchanged(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 - 1)), 2**31 - 1)

    def test_leading_zeros_are_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0000000000000000000000042"), 42)

    def test_malformed_values_are_none(self) -> None:
        for raw in (None, "", '""', "-1", "+5", "1.5", "1e3", "ten", "1 2", "0x10", '"-5"'):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_age_header_parses_same_rules(self) -> None:
        self.assertEqual(parse_age_header("12"), 12)
        self.assertIsNone(parse_age_header("-3"))


class MalformedDirectiveTests(unittest.TestCase):
    def test_max_age_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_max_age_negative_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_max_age_non_integer_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertIn("max-age", cc.malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicate_max_age_is_fine(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=-1, max-age=5")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertNotIn("stale-while-revalidate", cc.malformed)

    def test_malformed_age_header_gives_infinite_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, age_header="-1")
        self.assertTrue(math.isinf(age))

    def test_malformed_age_header_is_never_fresh(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age_header="junk")
        action = cache_action("", "max-age=3600", shared=False, age=age)
        self.assertEqual(action, REVALIDATE)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=oops", shared=False), 0)
        self.assertEqual(cache_action("", "max-age=oops", shared=False, age=0), REVALIDATE)


class SMaxAgeOverrideTests(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=10, s-maxage=100", shared=True), 100)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=10, s-maxage=100", shared=False), 10)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=10, s-maxage=bad", shared=False), 10)

    def test_shared_cache_with_s_maxage_only(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=7", shared=True), 7)
        self.assertEqual(freshness_lifetime("s-maxage=7", shared=False), 0)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=600, s-maxage=-1", shared=True), 0)
        self.assertEqual(freshness_lifetime('max-age=600, s-maxage=""', shared=True), 0)
        self.assertEqual(freshness_lifetime("max-age=600, s-maxage", shared=True), 0)

    def test_shared_malformed_s_maxage_counts_as_stale(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=600, s-maxage=-1", shared=True, age=1),
            REVALIDATE,
        )

    def test_s_maxage_clamped_in_freshness(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=99999999999", shared=True), 2**31)


class NoStorePrecedenceTests(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=600, no-store", shared=False, age=0), BYPASS
        )

    def test_request_no_store_bypasses_even_when_fresh(self) -> None:
        self.assertEqual(
            cache_action("no-store", "max-age=600", shared=True, age=0), BYPASS
        )

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        self.assertEqual(
            cache_action(
                "", "max-age=1, stale-while-revalidate=99, no-store", shared=False, age=5
            ),
            BYPASS,
        )

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(
            cache_action("", "no-cache, no-store", shared=False, age=0), BYPASS
        )

    def test_shared_cache_bypasses_private_response(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=600, private", shared=True, age=0), BYPASS
        )

    def test_private_cache_stores_private_response(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=600, private", shared=False, age=0), STORE_FRESH
        )


class CacheActionTests(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(cache_action("", "max-age=60", shared=False, age=59), STORE_FRESH)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(cache_action("", "max-age=60", shared=False, age=60), REVALIDATE)

    def test_request_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(cache_action("no-cache", "max-age=60", shared=False, age=0), REVALIDATE)

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(cache_action("", "max-age=60, no-cache", shared=False, age=0), REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        self.assertEqual(cache_action("max-age=5", "max-age=60", shared=False, age=10), REVALIDATE)
        self.assertEqual(cache_action("max-age=5", "max-age=60", shared=False, age=4), STORE_FRESH)

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(cache_action("", "max-age=10", shared=True, age=50), REVALIDATE)

    def test_missing_directive_is_stale(self) -> None:
        self.assertEqual(cache_action("", "", shared=True, age=0), REVALIDATE)

    def test_shared_uses_s_maxage_for_fresh_decision(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=5, s-maxage=50", shared=True, age=20), STORE_FRESH
        )
        self.assertEqual(
            cache_action("", "max-age=5, s-maxage=50", shared=False, age=20), REVALIDATE
        )

    def test_explicit_lifetime_overrides_headers(self) -> None:
        self.assertEqual(
            cache_action("", "", shared=False, age=3, lifetime=10), STORE_FRESH
        )


class StaleWhileRevalidateTests(unittest.TestCase):
    def test_stale_within_window_is_served_stale(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=10, stale-while-revalidate=30", shared=False, age=25),
            SERVE_STALE,
        )

    def test_stale_window_boundary_is_inclusive(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=10, stale-while-revalidate=30", shared=False, age=40),
            SERVE_STALE,
        )

    def test_stale_beyond_window_revalidates(self) -> None:
        self.assertEqual(
            cache_action("", "max-age=10, stale-while-revalidate=30", shared=False, age=41),
            REVALIDATE,
        )

    def test_must_revalidate_disables_serving_stale(self) -> None:
        self.assertEqual(
            cache_action(
                "", "max-age=10, stale-while-revalidate=30, must-revalidate",
                shared=False, age=25,
            ),
            REVALIDATE,
        )

    def test_response_no_cache_disables_serving_stale(self) -> None:
        self.assertEqual(
            cache_action(
                "", "max-age=10, stale-while-revalidate=30, no-cache",
                shared=False, age=25,
            ),
            REVALIDATE,
        )

    def test_swr_uses_shared_s_maxage_as_lifetime(self) -> None:
        self.assertEqual(
            cache_action(
                "", "max-age=1000, s-maxage=10, stale-while-revalidate=5",
                shared=True, age=12,
            ),
            SERVE_STALE,
        )


class CurrentAgeTests(unittest.TestCase):
    def test_no_age_header_no_delay_fresh_at_response(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=100)
        self.assertEqual(age, 0)

    def test_resident_time_adds_to_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=130, date=100)
        self.assertEqual(age, 30)

    def test_age_header_counts(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=100, age_header="15")
        self.assertEqual(age, 15)

    def test_apparent_age_from_stale_date(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=60)
        self.assertEqual(age, 40)

    def test_response_delay_included(self) -> None:
        age = current_age(request_time=90, response_time=100, now=100, date=100, age_header="5")
        self.assertEqual(age, 15)


if __name__ == "__main__":
    unittest.main()
