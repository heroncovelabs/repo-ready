import unittest

from repo_ready.http_cache_validator_d26o7b_147 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

DATE = "Wed, 21 Oct 2015 07:28:00 GMT"
DATE_TS = 1445412480.0  # epoch seconds for DATE


def _decide(response, request="", *, shared=True, age=None, elapsed=0.0, expires=None):
    """Response received at DATE_TS; ``elapsed`` seconds later the cache checks it."""
    return decide(
        request,
        response,
        shared=shared,
        request_time=DATE_TS,
        response_time=DATE_TS,
        now=DATE_TS + elapsed,
        date=DATE,
        expires=expires,
        age=age,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed_case_insensitively(self):
        cc = parse_cache_control("MAX-Age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.has("max-age"))

    def test_s_maxage_parsed_case_insensitively(self):
        cc = parse_cache_control("S-MAXAGE=120")
        self.assertEqual(cc.s_maxage, 120)

    def test_no_cache_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("No-Cache").no_cache)

    def test_no_store_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("NO-STORE").no_store)

    def test_stale_while_revalidate_parsed_case_insensitively(self):
        cc = parse_cache_control("Stale-While-Revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("IMMUTABLE").immutable)

    def test_private_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("Private").private)

    def test_public_parsed_case_insensitively(self):
        cc = parse_cache_control("PUBLIC")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_request_side_directives_parsed(self):
        cc = parse_cache_control("max-age=0, no-cache")
        self.assertEqual(cc.max_age, 0)
        self.assertTrue(cc.no_cache)

    def test_multiple_header_lines_combined(self):
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_quoted_delta_seconds_accepted(self):
        self.assertEqual(parse_cache_control('max-age="45"').max_age, 45)

    def test_quoted_field_list_with_comma_does_not_split(self):
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)
        self.assertNotIn("max-age", cc.malformed)

    def test_empty_and_none_input(self):
        self.assertIsNone(parse_cache_control(None).max_age)
        self.assertEqual(parse_cache_control("").directives, {})


class TestSharedVsPrivateLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        self.assertEqual(
            freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300
        )

    def test_s_maxage_ignored_by_private_cache(self):
        self.assertEqual(
            freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60
        )

    def test_expires_used_when_no_max_age(self):
        lifetime = freshness_lifetime(
            "public", shared=False, date=DATE, expires="Wed, 21 Oct 2015 07:29:00 GMT"
        )
        self.assertEqual(lifetime, 60)

    def test_no_explicit_lifetime_gives_zero(self):
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_current_age_uses_age_header_and_resident_time(self):
        age = current_age(
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 10,
            date=DATE,
            age="5",
        )
        self.assertEqual(age, 15)

    def test_current_age_uses_apparent_age_from_date(self):
        # Date is 20s before the response arrived: apparent age 20.
        age = current_age(
            request_time=DATE_TS + 20,
            response_time=DATE_TS + 20,
            now=DATE_TS + 20,
            date=DATE,
        )
        self.assertEqual(age, 20)


class TestActions(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self):
        d = _decide("max-age=60", elapsed=10)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_stale_without_swr_requires_revalidate(self):
        self.assertEqual(_decide("max-age=60", elapsed=61).action, REVALIDATE)

    def test_stale_within_swr_is_served_stale(self):
        d = _decide("max-age=60, stale-while-revalidate=30", elapsed=70)
        self.assertEqual(d.action, SERVE_STALE)

    def test_no_store_response_bypasses_cache(self):
        self.assertEqual(_decide("max-age=60, no-store").action, BYPASS)

    def test_no_store_request_bypasses_cache(self):
        self.assertEqual(_decide("max-age=60", "no-store").action, BYPASS)

    def test_private_response_bypasses_shared_cache(self):
        self.assertEqual(_decide("private, max-age=60").action, BYPASS)

    def test_private_response_stored_by_private_cache(self):
        d = _decide("private, max-age=60", shared=False, elapsed=1)
        self.assertEqual(d.action, STORE_FRESH)

    def test_response_no_cache_forces_revalidate_even_when_fresh(self):
        self.assertEqual(_decide("no-cache, max-age=60", elapsed=1).action, REVALIDATE)

    def test_request_no_cache_forces_revalidate_even_when_fresh(self):
        self.assertEqual(
            _decide("max-age=60", "no-cache", elapsed=1).action, REVALIDATE
        )

    def test_request_max_age_exceeded_forces_revalidate(self):
        d = _decide("max-age=60", "max-age=5", elapsed=10)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.reason, "request max-age exceeded")

    def test_must_revalidate_blocks_serve_stale(self):
        d = _decide("max-age=60, stale-while-revalidate=30, must-revalidate", elapsed=70)
        self.assertEqual(d.action, REVALIDATE)

    def test_same_inputs_give_same_decision(self):
        first = _decide("max-age=60, stale-while-revalidate=30", elapsed=70)
        second = _decide("max-age=60, stale-while-revalidate=30", elapsed=70)
        self.assertEqual(first, second)


class TestSMaxAgeOverride(unittest.TestCase):
    def test_s_maxage_extends_freshness_in_shared_cache(self):
        self.assertEqual(
            _decide("max-age=10, s-maxage=100", elapsed=50).action, STORE_FRESH
        )

    def test_max_age_only_applies_in_private_cache_when_s_maxage_present(self):
        self.assertEqual(
            _decide("max-age=10, s-maxage=100", shared=False, elapsed=50).action,
            REVALIDATE,
        )


class TestNoStorePrecedence(unittest.TestCase):
    def test_no_store_beats_fresh_response(self):
        d = _decide("max-age=600, no-store", elapsed=0)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_no_store_beats_s_maxage(self):
        self.assertEqual(
            _decide("s-maxage=600, no-store", elapsed=1).action, BYPASS
        )

    def test_no_store_beats_stale_while_revalidate(self):
        d = _decide("max-age=10, stale-while-revalidate=600, no-store", elapsed=20)
        self.assertEqual(d.action, BYPASS)

    def test_request_no_store_beats_no_cache(self):
        self.assertEqual(
            _decide("no-cache, max-age=60", "no-store, no-cache").action, BYPASS
        )

    def test_no_store_beats_private_cache_freshness(self):
        self.assertEqual(
            _decide("max-age=60, no-store", shared=False).action, BYPASS
        )


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_staleness_inside_window_serves_stale(self):
        d = _decide("max-age=60, stale-while-revalidate=30", elapsed=85)
        self.assertEqual(d.action, SERVE_STALE)
        self.assertEqual(d.current_age, 85)

    def test_staleness_at_window_edge_serves_stale(self):
        self.assertEqual(
            _decide("max-age=60, stale-while-revalidate=30", elapsed=90).action,
            SERVE_STALE,
        )

    def test_staleness_past_window_revalidates(self):
        self.assertEqual(
            _decide("max-age=60, stale-while-revalidate=30", elapsed=91).action,
            REVALIDATE,
        )

    def test_swr_window_uses_shared_s_maxage_lifetime(self):
        d = _decide("max-age=5, s-maxage=60, stale-while-revalidate=30", elapsed=70)
        self.assertEqual(d.action, SERVE_STALE)
        self.assertEqual(d.freshness_lifetime, 60)

    def test_swr_not_applied_when_response_no_cache(self):
        d = _decide("no-cache, max-age=10, stale-while-revalidate=300", elapsed=20)
        self.assertEqual(d.action, REVALIDATE)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_non_integer_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=1.5")
        self.assertIn("max-age", cc.malformed)

    def test_alphabetic_max_age_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=abc").malformed)

    def test_missing_max_age_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age").malformed)
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)

    def test_plus_sign_and_whitespace_inside_value_are_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=+5").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=" 5"').malformed)

    def test_unterminated_quote_is_malformed(self):
        self.assertIn("max-age", parse_cache_control('max-age="5').malformed)

    def test_malformed_max_age_gives_zero_lifetime(self):
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False), 0)
        self.assertEqual(_decide("max-age=-1", elapsed=0).action, REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self):
        self.assertEqual(
            freshness_lifetime("max-age=600, s-maxage=abc", shared=True), 0
        )
        self.assertEqual(
            _decide("max-age=600, s-maxage=abc", elapsed=1).action, REVALIDATE
        )

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        self.assertEqual(
            freshness_lifetime("max-age=600, s-maxage=abc", shared=False), 600
        )
        self.assertEqual(
            _decide("max-age=600, s-maxage=-5", shared=False, elapsed=1).action,
            STORE_FRESH,
        )

    def test_malformed_s_maxage_makes_response_stale_with_swr(self):
        d = _decide("s-maxage=x, stale-while-revalidate=60", elapsed=30)
        self.assertEqual(d.action, SERVE_STALE)

    def test_malformed_stale_while_revalidate_is_ignored(self):
        d = _decide("max-age=10, stale-while-revalidate=-3", elapsed=20)
        self.assertEqual(d.action, REVALIDATE)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_identical_duplicate_max_age_is_accepted(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertNotIn("max-age", cc.malformed)
        self.assertEqual(cc.max_age, 10)

    def test_malformed_request_max_age_forces_revalidate(self):
        self.assertEqual(
            _decide("max-age=60", "max-age=-1", elapsed=1).action, REVALIDATE
        )

    def test_malformed_age_header_does_not_crash_and_is_stale(self):
        d = _decide("max-age=60", age="-4", elapsed=1)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.current_age, MAX_DELTA_SECONDS + 1)

    def test_non_numeric_age_header_does_not_crash(self):
        self.assertEqual(
            _decide("max-age=60", age="soon", elapsed=1).action, REVALIDATE
        )

    def test_invalid_date_header_does_not_crash(self):
        d = decide(
            "",
            "max-age=60",
            shared=True,
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 5,
            date="not a date",
        )
        self.assertEqual(d.action, STORE_FRESH)

    def test_invalid_expires_header_gives_zero_lifetime(self):
        self.assertEqual(
            freshness_lifetime("public", shared=True, date=DATE, expires="never"), 0
        )

    def test_delta_seconds_clamped_to_2_31(self):
        self.assertEqual(
            parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS
        )
        self.assertEqual(
            parse_cache_control("max-age=2147483648").max_age, MAX_DELTA_SECONDS
        )

    def test_delta_seconds_at_2_31_unchanged(self):
        self.assertEqual(
            parse_cache_control("max-age=2147483647").max_age, 2147483647
        )

    def test_huge_digit_string_clamped_without_error(self):
        self.assertEqual(parse_delta_seconds("9" * 5000), MAX_DELTA_SECONDS)

    def test_parse_delta_seconds_rejects_bad_input(self):
        for raw in [None, "", "-1", "1e3", "0x10", "12 3", "--5", "٣"]:
            self.assertIsNone(parse_delta_seconds(raw), raw)

    def test_parse_delta_seconds_accepts_quoted_digits(self):
        self.assertEqual(parse_delta_seconds('"42"'), 42)
        self.assertEqual(parse_delta_seconds("007"), 7)


if __name__ == "__main__":
    unittest.main()
