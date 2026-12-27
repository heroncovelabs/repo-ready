import unittest

from repo_ready.http_cache_validator_d27o9b_074 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_numeric_directives_parsed(self):
        cc = parse_cache_control("max-age=60, s-maxage=120, stale-while-revalidate=30")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_case_insensitive(self):
        cc = parse_cache_control("MAX-Age=5, No-Store, PRIVATE, Public, IMMUTABLE, No-Cache")
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.no_cache)

    def test_quoted_numeric_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_quoted_string_with_comma_does_not_split(self):
        cc = parse_cache_control('foo="a, max-age=0", max-age=10')
        self.assertEqual(cc.max_age, 10)
        self.assertIn("foo", cc.unknown)

    def test_none_and_empty_header(self):
        for header in (None, "", "   "):
            cc = parse_cache_control(header)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)
            self.assertEqual(cc.malformed, frozenset())

    def test_delta_clamped_to_2_pow_31(self):
        self.assertEqual(parse_cache_control(f"max-age={2**31 + 500}").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-age=99999999999999999999").max_age, 2**31)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)

    def test_malformed_negative_max_age(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_malformed_non_integer_values(self):
        for header in ("max-age=1.5", "max-age=abc", "max-age=10s", "max-age=+5", "max-age=0x10", 'max-age=""'):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_malformed_missing_value(self):
        for header in ("max-age", "max-age=", "s-maxage=", "stale-while-revalidate"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                name = header.split("=")[0]
                self.assertIn(name, cc.malformed)

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicates_are_fine(self):
        self.assertEqual(parse_cache_control("max-age=10, max-age=10").max_age, 10)

    def test_malformed_never_raises_on_garbage(self):
        for header in ('"', ",,,", "=", "max-age=\"5", "\\", ";;;"):
            with self.subTest(header=header):
                parse_cache_control(header)


class TestFreshnessLifetime(unittest.TestCase):
    def test_private_cache_ignores_s_maxage(self):
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)

    def test_max_age_used_when_no_s_maxage(self):
        self.assertEqual(freshness_lifetime("max-age=60", shared=True), 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        for header in ("s-maxage=-5, max-age=60", "s-maxage=abc, max-age=60", "s-maxage, max-age=60"):
            with self.subTest(header=header):
                self.assertEqual(freshness_lifetime(header, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        self.assertEqual(freshness_lifetime("s-maxage=-5, max-age=60", shared=False), 60)

    def test_malformed_max_age_is_stale(self):
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False), 0)
        self.assertEqual(freshness_lifetime("max-age=-1", shared=True), 0)

    def test_no_directives_means_zero(self):
        self.assertEqual(freshness_lifetime(None, shared=True), 0)
        self.assertEqual(freshness_lifetime("public", shared=False), 0)

    def test_lifetime_clamped(self):
        self.assertEqual(freshness_lifetime("s-maxage=99999999999", shared=True), 2**31)


class TestCurrentAge(unittest.TestCase):
    def kwargs(self, **overrides):
        base = dict(age_header=None, date=1000.0, request_time=1000.0, response_time=1000.0, now=1000.0)
        base.update(overrides)
        return base

    def test_fresh_response_age_zero(self):
        self.assertEqual(current_age(**self.kwargs()), 0)

    def test_resident_time_adds_to_age(self):
        self.assertEqual(current_age(**self.kwargs(now=1030.0)), 30)

    def test_age_header_is_used(self):
        self.assertEqual(current_age(**self.kwargs(age_header="45", now=1000.0)), 45)

    def test_apparent_age_from_date_skew(self):
        # Origin Date is 20s before the response arrived, so apparent age wins.
        self.assertEqual(current_age(**self.kwargs(date=980.0, age_header="5")), 20)

    def test_malformed_age_header_is_unknown(self):
        for header in ("-3", "1.5", "abc", "", "7s"):
            with self.subTest(header=header):
                self.assertIsNone(current_age(**self.kwargs(age_header=header)))

    def test_quoted_age_header_accepted(self):
        self.assertEqual(current_age(**self.kwargs(age_header='"12"')), 12)


class TestDecisions(unittest.TestCase):
    def decide(self, response, request=None, *, shared=True, age=0):
        return decide_action(response, request, shared=shared, age=age)

    def test_fresh_store(self):
        d = self.decide("max-age=60", age=10)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_stale_without_swr_revalidates(self):
        self.assertEqual(self.decide("max-age=60", age=60).action, CacheAction.REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self):
        # max-age alone would be stale at age 100, but s-maxage=300 keeps it fresh.
        self.assertEqual(self.decide("max-age=60, s-maxage=300", age=100).action, CacheAction.STORE_FRESH)

    def test_s_maxage_ignored_by_private_cache(self):
        self.assertEqual(
            self.decide("max-age=60, s-maxage=300", shared=False, age=100).action,
            CacheAction.REVALIDATE,
        )

    def test_malformed_s_maxage_makes_response_stale_in_shared_cache(self):
        self.assertEqual(self.decide("s-maxage=-1, max-age=60", age=0).action, CacheAction.REVALIDATE)

    def test_malformed_s_maxage_still_fresh_for_private_cache(self):
        self.assertEqual(
            self.decide("s-maxage=-1, max-age=60", shared=False, age=0).action,
            CacheAction.STORE_FRESH,
        )

    def test_no_store_precedence_over_fresh(self):
        self.assertEqual(self.decide("no-store, max-age=600", age=0).action, CacheAction.BYPASS)

    def test_no_store_precedence_over_swr(self):
        d = self.decide("no-store, max-age=10, stale-while-revalidate=100", age=50)
        self.assertEqual(d.action, CacheAction.BYPASS)

    def test_request_no_store_precedence(self):
        self.assertEqual(self.decide("max-age=600", "No-Store", age=0).action, CacheAction.BYPASS)

    def test_no_store_precedence_over_no_cache(self):
        self.assertEqual(self.decide("no-store, no-cache", age=0).action, CacheAction.BYPASS)

    def test_private_response_bypasses_shared_cache_only(self):
        self.assertEqual(self.decide("private, max-age=60", shared=True, age=0).action, CacheAction.BYPASS)
        self.assertEqual(self.decide("private, max-age=60", shared=False, age=0).action, CacheAction.STORE_FRESH)

    def test_public_is_not_a_bypass(self):
        self.assertEqual(self.decide("public, max-age=60", age=0).action, CacheAction.STORE_FRESH)

    def test_stale_while_revalidate_serves_stale_in_window(self):
        d = self.decide("max-age=60, stale-while-revalidate=30", age=75)
        self.assertEqual(d.action, CacheAction.SERVE_STALE)
        self.assertEqual(d.reason, "stale-while-revalidate window")

    def test_stale_while_revalidate_window_boundary(self):
        self.assertEqual(self.decide("max-age=60, stale-while-revalidate=30", age=89).action, CacheAction.SERVE_STALE)
        self.assertEqual(self.decide("max-age=60, stale-while-revalidate=30", age=90).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_malformed_gives_no_window(self):
        self.assertEqual(
            self.decide("max-age=60, stale-while-revalidate=-5", age=61).action,
            CacheAction.REVALIDATE,
        )

    def test_must_revalidate_blocks_stale_while_revalidate(self):
        self.assertEqual(
            self.decide("max-age=60, stale-while-revalidate=30, must-revalidate", age=70).action,
            CacheAction.REVALIDATE,
        )

    def test_no_cache_response_always_revalidates(self):
        self.assertEqual(self.decide("no-cache, max-age=600", age=0).action, CacheAction.REVALIDATE)

    def test_request_no_cache_revalidates(self):
        self.assertEqual(self.decide("max-age=600", "no-cache", age=0).action, CacheAction.REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self):
        self.assertEqual(self.decide("max-age=600", "max-age=5", age=6).action, CacheAction.REVALIDATE)
        self.assertEqual(self.decide("max-age=600", "max-age=5", age=5).action, CacheAction.STORE_FRESH)

    def test_malformed_request_max_age_revalidates(self):
        self.assertEqual(self.decide("max-age=600", "max-age=-1", age=0).action, CacheAction.REVALIDATE)

    def test_unknown_age_revalidates(self):
        self.assertEqual(self.decide("max-age=600", age=None).action, CacheAction.REVALIDATE)

    def test_unknown_age_not_rescued_by_swr(self):
        self.assertEqual(
            self.decide("max-age=10, stale-while-revalidate=99999", age=None).action,
            CacheAction.REVALIDATE,
        )

    def test_accepts_parsed_records(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(self.decide(cc, age=1).action, CacheAction.STORE_FRESH)

    def test_deterministic(self):
        first = self.decide("max-age=60, stale-while-revalidate=30", age=70)
        for _ in range(5):
            self.assertEqual(self.decide("max-age=60, stale-while-revalidate=30", age=70), first)


if __name__ == "__main__":
    unittest.main()
