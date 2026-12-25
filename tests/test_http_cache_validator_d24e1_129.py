import unittest

from repo_ready.http_cache_validator_d24e1_129 import (
    AGE_MAX,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParsingCase(unittest.TestCase):
    def test_max_age_uppercase_name_and_value_parsed(self) -> None:
        cc = parse_cache_control("MAX-AGE=60")
        self.assertEqual(cc.max_age, 60)

    def test_s_maxage_mixed_case_parsed(self) -> None:
        cc = parse_cache_control("S-MaxAge=30")
        self.assertEqual(cc.s_maxage, 30)

    def test_stale_while_revalidate_case_insensitive(self) -> None:
        cc = parse_cache_control("Stale-While-Revalidate=15")
        self.assertEqual(cc.stale_while_revalidate, 15)

    def test_flag_directives_case_insensitive(self) -> None:
        cc = parse_cache_control("NO-CACHE, No-Store, IMMUTABLE, Private, PUBLIC")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_flags_default_false(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertFalse(cc.no_cache)
        self.assertFalse(cc.no_store)
        self.assertFalse(cc.immutable)
        self.assertFalse(cc.private)
        self.assertFalse(cc.public)

    def test_none_and_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control("").malformed, frozenset())

    def test_list_of_header_values_is_joined(self) -> None:
        cc = parse_cache_control(["max-age=5", "no-cache"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_cache)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, x-custom=1, max-age=9")
        self.assertEqual(cc.max_age, 9)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_field_list_does_not_split_on_comma(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age=7')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 7)


class TestDeltaSecondsBounds(unittest.TestCase):
    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)

    def test_exact_limit_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_just_above_limit_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)

    def test_huge_value_clamped_without_error(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 5000), AGE_MAX)

    def test_huge_max_age_in_header_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(cc.malformed, frozenset())

    def test_leading_zeros_accepted(self) -> None:
        self.assertEqual(parse_delta_seconds("00042"), 42)


class TestMalformedValues(unittest.TestCase):
    """C3: malformed age directives are rejected without raising."""

    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_negative_s_maxage_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIn("s-maxage", cc.malformed)

    def test_negative_stale_while_revalidate_is_malformed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=-2")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIn("stale-while-revalidate", cc.malformed)

    def test_fractional_value_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=1.5").malformed)

    def test_plus_sign_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=+5").malformed)

    def test_non_ascii_digits_are_malformed(self) -> None:
        # Superscript two passes str.isdigit() but is not an RFC digit.
        self.assertIn("max-age", parse_cache_control("max-age=\u00b2").malformed)

    def test_hex_and_words_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=0x10, s-maxage=ten")
        self.assertIn("max-age", cc.malformed)
        self.assertIn("s-maxage", cc.malformed)

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_empty_value_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=""').malformed)

    def test_quoted_negative_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control('max-age="-3"').malformed)

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=10")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)
        cc = parse_cache_control("max-age=5, max-age=10, max-age=5")
        self.assertIsNone(cc.max_age)

    def test_identical_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_parse_delta_seconds_rejects_non_strings(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(12))

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_age_header_is_stale_not_crash(self) -> None:
        self.assertEqual(current_age("-4", 0, 0), AGE_MAX)
        self.assertEqual(current_age("junk", 0, 0), AGE_MAX)

    def test_malformed_age_header_makes_decision_revalidate(self) -> None:
        d = decide("", "max-age=100", shared=False, age_header="-1")
        self.assertEqual(d.action, "revalidate")

    def test_malformed_request_max_age_forces_revalidate(self) -> None:
        d = decide("max-age=-1", "max-age=100", shared=False, now=5)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "request-max-age-exceeded")

    def test_malformed_stale_while_revalidate_grants_no_window(self) -> None:
        d = decide(
            "", "max-age=10, stale-while-revalidate=-1",
            shared=False, response_time=0, now=11,
        )
        self.assertEqual(d.action, "revalidate")


class TestSMaxageOverride(unittest.TestCase):
    """C4: s-maxage overrides max-age in shared caches only."""

    def test_shared_cache_uses_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_alone_private_cache_has_no_lifetime(self) -> None:
        cc = parse_cache_control("s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_s_maxage_zero_overrides_larger_max_age(self) -> None:
        cc = parse_cache_control("max-age=500, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_does_not_fall_back_in_shared(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_malformed_s_maxage_shared_decision_is_not_fresh(self) -> None:
        d = decide("", "max-age=100, s-maxage=x", shared=True, now=1)
        self.assertNotEqual(d.action, "store_fresh")
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_private_decision_is_fresh(self) -> None:
        d = decide("", "max-age=100, s-maxage=x", shared=False, now=1)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual(d.freshness_lifetime, 100)

    def test_s_maxage_clamped_in_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=99999999999")
        self.assertEqual(freshness_lifetime(cc, shared=True), 2**31)

    def test_no_directives_means_no_freshness(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_counts(self) -> None:
        self.assertEqual(current_age(None, 100, 130), 30)

    def test_age_header_added_to_resident_time(self) -> None:
        self.assertEqual(current_age("20", 100, 130), 50)

    def test_now_before_response_time_not_negative(self) -> None:
        self.assertEqual(current_age(None, 100, 50), 0)

    def test_age_header_clamped(self) -> None:
        self.assertEqual(current_age("99999999999", 0, 0), 2**31)


class TestDecisionBasics(unittest.TestCase):
    def test_fresh_within_lifetime_stores(self) -> None:
        d = decide("", "max-age=60", shared=False, response_time=0, now=59)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual(d.current_age, 59)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_exactly_at_lifetime_is_stale(self) -> None:
        d = decide("", "max-age=60", shared=False, response_time=0, now=60)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "stale")

    def test_stale_without_swr_revalidates(self) -> None:
        d = decide("", "max-age=10", shared=True, response_time=0, now=500)
        self.assertEqual(d.action, "revalidate")

    def test_shared_cache_serves_by_s_maxage_not_max_age(self) -> None:
        d = decide("", "max-age=1000, s-maxage=5", shared=True, now=10)
        self.assertEqual(d.action, "revalidate")
        d = decide("", "max-age=1000, s-maxage=5", shared=False, now=10)
        self.assertEqual(d.action, "store_fresh")

    def test_request_max_age_limits_freshness(self) -> None:
        d = decide("max-age=5", "max-age=100", shared=False, now=10)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "request-max-age-exceeded")

    def test_request_max_age_satisfied_is_fresh(self) -> None:
        d = decide("max-age=50", "max-age=100", shared=False, now=10)
        self.assertEqual(d.action, "store_fresh")

    def test_age_header_pushes_response_stale(self) -> None:
        d = decide("", "max-age=60", shared=False, age_header="60")
        self.assertEqual(d.action, "revalidate")

    def test_result_is_deterministic(self) -> None:
        args = ("", "max-age=10, stale-while-revalidate=5")
        first = decide(*args, shared=True, response_time=0, now=12)
        second = decide(*args, shared=True, response_time=0, now=12)
        self.assertEqual(first, second)


class TestNoStorePrecedence(unittest.TestCase):
    """C4: no-store wins over every freshness signal."""

    def test_response_no_store_beats_fresh_max_age(self) -> None:
        d = decide("", "max-age=600, no-store", shared=False, now=1)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "response-no-store")

    def test_response_no_store_beats_stale_while_revalidate(self) -> None:
        d = decide(
            "", "max-age=10, stale-while-revalidate=100, no-store",
            shared=True, now=12,
        )
        self.assertEqual(d.action, "bypass")

    def test_request_no_store_bypasses_fresh_response(self) -> None:
        d = decide("no-store", "max-age=600", shared=False, now=1)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "request-no-store")

    def test_no_store_beats_no_cache(self) -> None:
        d = decide("", "no-cache, no-store", shared=False)
        self.assertEqual(d.action, "bypass")

    def test_no_store_is_case_insensitive(self) -> None:
        d = decide("", "NO-STORE", shared=True)
        self.assertEqual(d.action, "bypass")


class TestSharedPrivate(unittest.TestCase):
    def test_private_response_bypasses_shared_cache(self) -> None:
        d = decide("", "max-age=600, private", shared=True, now=1)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "private-response-in-shared-cache")

    def test_private_response_fresh_in_private_cache(self) -> None:
        d = decide("", "max-age=600, private", shared=False, now=1)
        self.assertEqual(d.action, "store_fresh")

    def test_public_response_fresh_in_shared_cache(self) -> None:
        d = decide("", "max-age=600, public", shared=True, now=1)
        self.assertEqual(d.action, "store_fresh")


class TestNoCache(unittest.TestCase):
    def test_response_no_cache_forces_revalidate_even_when_fresh(self) -> None:
        d = decide("", "max-age=600, no-cache", shared=False, now=1)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "response-no-cache")

    def test_request_no_cache_forces_revalidate(self) -> None:
        d = decide("no-cache", "max-age=600", shared=False, now=1)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "request-no-cache")


class TestStaleWhileRevalidate(unittest.TestCase):
    """C4: stale-while-revalidate window semantics."""

    def test_within_window_serves_stale(self) -> None:
        d = decide(
            "", "max-age=10, stale-while-revalidate=30",
            shared=False, response_time=0, now=35,
        )
        self.assertEqual(d.action, "serve_stale")
        self.assertEqual(d.reason, "stale-while-revalidate")

    def test_exactly_at_window_end_serves_stale(self) -> None:
        d = decide(
            "", "max-age=10, stale-while-revalidate=30",
            shared=False, response_time=0, now=40,
        )
        self.assertEqual(d.action, "serve_stale")

    def test_past_window_revalidates(self) -> None:
        d = decide(
            "", "max-age=10, stale-while-revalidate=30",
            shared=False, response_time=0, now=41,
        )
        self.assertEqual(d.action, "revalidate")

    def test_zero_max_age_with_window_serves_stale(self) -> None:
        d = decide(
            "", "stale-while-revalidate=5",
            shared=False, response_time=0, now=3,
        )
        self.assertEqual(d.action, "serve_stale")

    def test_no_window_and_zero_lifetime_revalidates(self) -> None:
        d = decide("", "max-age=0", shared=False, response_time=0, now=0)
        self.assertEqual(d.action, "revalidate")

    def test_swr_uses_shared_lifetime_from_s_maxage(self) -> None:
        d = decide(
            "", "max-age=1000, s-maxage=10, stale-while-revalidate=20",
            shared=True, response_time=0, now=25,
        )
        self.assertEqual(d.action, "serve_stale")
        self.assertEqual(d.freshness_lifetime, 10)

    def test_swr_does_not_apply_to_no_cache(self) -> None:
        d = decide(
            "", "max-age=10, stale-while-revalidate=30, no-cache",
            shared=False, response_time=0, now=12,
        )
        self.assertEqual(d.action, "revalidate")

    def test_swr_with_request_max_age_exceeded_revalidates(self) -> None:
        d = decide(
            "max-age=5", "max-age=10, stale-while-revalidate=30",
            shared=False, response_time=0, now=12,
        )
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "request-max-age-exceeded")


class TestImmutable(unittest.TestCase):
    def test_immutable_parsed_and_fresh_response_stored(self) -> None:
        cc = parse_cache_control("max-age=31536000, immutable")
        self.assertTrue(cc.immutable)
        d = decide("", "max-age=31536000, immutable", shared=True, now=1)
        self.assertEqual(d.action, "store_fresh")


if __name__ == "__main__":
    unittest.main()
