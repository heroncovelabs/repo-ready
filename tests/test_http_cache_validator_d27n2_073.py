import unittest

from repo_ready.http_cache_validator_d27n2_073 import (
    DELTA_SECONDS_MAX,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParsing(unittest.TestCase):
    def test_max_age_parsed(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.values["max-age"], 60)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=60, S-Maxage=30, No-Cache, NO-STORE")
        self.assertEqual(cc.values["max-age"], 60)
        self.assertEqual(cc.values["s-maxage"], 30)
        self.assertTrue(cc.has("no-cache"))
        self.assertTrue(cc.has("no-store"))

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(cc.values["stale-while-revalidate"], 5)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=1, immutable").has("immutable"))

    def test_private_and_public_parsed(self):
        self.assertTrue(parse_cache_control("PRIVATE").has("private"))
        self.assertTrue(parse_cache_control("public, max-age=1").has("public"))

    def test_quoted_delta_seconds_accepted(self):
        cc = parse_cache_control('max-age="120"')
        self.assertEqual(cc.values["max-age"], 120)

    def test_quoted_field_list_does_not_split_on_comma(self):
        cc = parse_cache_control('private="Set-Cookie, X-A", max-age=5')
        self.assertTrue(cc.has("private"))
        self.assertEqual(cc.values["max-age"], 5)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("x-custom=1, max-age=3")
        self.assertEqual(cc.values, {"max-age": 3})
        self.assertEqual(cc.malformed, frozenset())

    def test_empty_and_none_headers(self):
        self.assertEqual(parse_cache_control(None).values, {})
        self.assertEqual(parse_cache_control("").flags, frozenset())


class TestDeltaSecondsBounds(unittest.TestCase):
    def test_value_above_two_pow_31_clamps(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)

    def test_value_exactly_two_pow_31_kept(self):
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_huge_value_clamps_without_int_conversion_error(self):
        self.assertEqual(parse_delta_seconds("9" * 5000), DELTA_SECONDS_MAX)

    def test_leading_zeros_do_not_count_as_digits_of_size(self):
        self.assertEqual(parse_delta_seconds("0000000042"), 42)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertNotIn("max-age", cc.values)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("max-age=1.5", "max-age=abc", "max-age=+5", "max-age=", "max-age"):
            with self.subTest(raw=raw):
                self.assertTrue(parse_cache_control(raw).is_malformed("max-age"))

    def test_non_ascii_digits_are_malformed(self):
        self.assertIsNone(parse_delta_seconds("\u0661\u0662"))

    def test_malformed_s_maxage_is_malformed(self):
        self.assertTrue(parse_cache_control("s-maxage=-5").is_malformed("s-maxage"))

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertNotIn("max-age", cc.values)

    def test_malformed_max_age_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_age_header_does_not_crash_and_is_stale(self):
        for raw in ("-3", "x", "1.0"):
            with self.subTest(raw=raw):
                self.assertEqual(current_age(age_header=raw), DELTA_SECONDS_MAX)
                d = decide(None, "max-age=100", age_header=raw)
                self.assertEqual(d.action, "revalidate")

    def test_garbage_request_header_does_not_crash(self):
        d = decide("max-age=-1, no-cache=,,,", "max-age=10")
        self.assertIn(d.action, {"store_fresh", "revalidate", "serve_stale", "bypass"})


class TestFreshnessAndAge(unittest.TestCase):
    def test_max_age_is_lifetime_for_private_cache(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_current_age_adds_resident_time(self):
        self.assertEqual(current_age(age_header="5", resident_time=7), 12)

    def test_current_age_uses_larger_of_header_and_apparent(self):
        self.assertEqual(current_age(age_header="5", apparent_age=9), 9)

    def test_no_directives_means_zero_lifetime(self):
        self.assertEqual(freshness_lifetime(parse_cache_control(None), shared=True), 0)


class TestDecisions(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self):
        d = decide(None, "max-age=60", resident_time=10)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual(d.freshness_lifetime, 60)

    def test_stale_response_revalidates(self):
        self.assertEqual(decide(None, "max-age=60", resident_time=60).action, "revalidate")

    def test_s_maxage_override_changes_shared_decision(self):
        resp = "max-age=600, s-maxage=5"
        self.assertEqual(decide(None, resp, shared=True, resident_time=10).action, "revalidate")
        self.assertEqual(decide(None, resp, shared=False, resident_time=10).action, "store_fresh")

    def test_malformed_s_maxage_makes_shared_response_stale(self):
        d = decide(None, "max-age=600, s-maxage=\"-1\"", shared=True)
        self.assertEqual(d.action, "revalidate")

    def test_malformed_s_maxage_ignored_for_private_cache(self):
        d = decide(None, "max-age=600, s-maxage=-1", shared=False)
        self.assertEqual(d.action, "store_fresh")

    def test_response_no_store_takes_precedence_over_fresh(self):
        d = decide(None, "max-age=600, no-store")
        self.assertEqual(d.action, "bypass")

    def test_request_no_store_takes_precedence_over_fresh(self):
        self.assertEqual(decide("no-store", "max-age=600").action, "bypass")

    def test_no_store_takes_precedence_over_serve_stale(self):
        d = decide(None, "max-age=1, stale-while-revalidate=100, no-store", resident_time=5)
        self.assertEqual(d.action, "bypass")

    def test_no_store_takes_precedence_over_no_cache(self):
        self.assertEqual(decide(None, "no-cache, no-store").action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self):
        self.assertEqual(decide(None, "private, max-age=60", shared=True).action, "bypass")
        self.assertEqual(decide(None, "private, max-age=60", shared=False).action, "store_fresh")

    def test_public_response_stored_in_shared_cache(self):
        self.assertEqual(decide(None, "public, max-age=60", shared=True).action, "store_fresh")

    def test_no_cache_forces_revalidation_even_when_fresh(self):
        self.assertEqual(decide(None, "max-age=60, no-cache").action, "revalidate")

    def test_request_no_cache_forces_revalidation_even_when_fresh(self):
        self.assertEqual(decide("no-cache", "max-age=60").action, "revalidate")

    def test_stale_while_revalidate_serves_stale_within_window(self):
        d = decide(None, "max-age=10, stale-while-revalidate=30", resident_time=35)
        self.assertEqual(d.action, "serve_stale")

    def test_stale_while_revalidate_window_expires(self):
        d = decide(None, "max-age=10, stale-while-revalidate=30", resident_time=41)
        self.assertEqual(d.action, "revalidate")

    def test_stale_while_revalidate_boundary_inclusive(self):
        d = decide(None, "max-age=10, stale-while-revalidate=30", resident_time=40)
        self.assertEqual(d.action, "serve_stale")

    def test_no_cache_disables_stale_while_revalidate(self):
        d = decide(None, "max-age=10, stale-while-revalidate=30, no-cache", resident_time=15)
        self.assertEqual(d.action, "revalidate")

    def test_malformed_stale_while_revalidate_is_not_served_stale(self):
        d = decide(None, "max-age=10, stale-while-revalidate=-3", resident_time=11)
        self.assertEqual(d.action, "revalidate")

    def test_immutable_fresh_response_is_stored_fresh(self):
        self.assertEqual(decide(None, "max-age=60, immutable").action, "store_fresh")

    def test_decisions_are_deterministic(self):
        args = (None, "max-age=10, stale-while-revalidate=5")
        first = decide(*args, resident_time=12)
        for _ in range(3):
            self.assertEqual(decide(*args, resident_time=12), first)


if __name__ == "__main__":
    unittest.main()
