import unittest

from repo_ready.http_cache_validator_d26o7a_059 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

# Epoch seconds used across the tests.  The response is stored at T0 with a
# Date header equal to T0, so the apparent age is zero.
T0 = 1_700_000_000
DATE = "Tue, 14 Nov 2023 22:13:20 GMT"  # == T0
EXPIRES_PLUS_100 = "Tue, 14 Nov 2023 22:15:00 GMT"  # == T0 + 100


def decide(
    cache_control: str | None,
    *,
    shared: bool = True,
    age: int = 0,
    request_cache_control: str | None = None,
    extra: dict | None = None,
):
    response = {"Date": DATE}
    if cache_control is not None:
        response["Cache-Control"] = cache_control
    if extra:
        response.update(extra)
    request = {}
    if request_cache_control is not None:
        request["Cache-Control"] = request_cache_control
    return decide_cache_action(
        request_headers=request,
        response_headers=response,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + age,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_is_parsed_case_insensitively(self):
        cc = parse_cache_control("MAX-Age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_s_maxage_is_parsed_case_insensitively(self):
        self.assertEqual(parse_cache_control("S-MAXAGE=30").s_maxage, 30)

    def test_stale_while_revalidate_is_parsed(self):
        cc = parse_cache_control("max-age=10, Stale-While-Revalidate=99")
        self.assertEqual(cc.stale_while_revalidate, 99)

    def test_no_cache_no_store_flags_are_parsed_case_insensitively(self):
        cc = parse_cache_control("No-Cache, NO-STORE")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_immutable_flag_is_parsed(self):
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)

    def test_private_and_public_flags_are_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertFalse(parse_cache_control("PRIVATE").public)
        self.assertTrue(parse_cache_control("Public").public)
        self.assertFalse(parse_cache_control("Public").private)

    def test_private_field_names_are_recorded_and_lowercased(self):
        cc = parse_cache_control('private="Set-Cookie, X-Token"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("set-cookie", "x-token"))

    def test_no_cache_field_names_are_recorded(self):
        cc = parse_cache_control('no-cache="Vary"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("vary",))

    def test_request_directives_are_parsed(self):
        cc = parse_cache_control("max-age=5, min-fresh=7, max-stale=9, only-if-cached")
        self.assertEqual((cc.max_age, cc.min_fresh, cc.max_stale), (5, 7, 9))
        self.assertTrue(cc.only_if_cached)

    def test_bare_max_stale_accepts_any_staleness(self):
        self.assertEqual(parse_cache_control("max-stale").max_stale, MAX_DELTA_SECONDS)

    def test_multiple_header_values_are_combined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_quoted_delta_seconds_are_accepted(self):
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_quoted_string_may_contain_commas(self):
        cc = parse_cache_control('private="a,b", max-age=3')
        self.assertEqual(cc.private_fields, ("a", "b"))
        self.assertEqual(cc.max_age, 3)

    def test_unknown_directives_and_empty_input_are_ignored(self):
        self.assertEqual(parse_cache_control(""), parse_cache_control(None))
        cc = parse_cache_control("x-custom=1, , ")
        self.assertEqual(cc.malformed, frozenset())
        self.assertIsNone(cc.max_age)

    def test_large_value_is_clamped_to_two_to_the_31(self):
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)


class TestMalformedInput(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("1.5", "abc", "1e3", "+5", "0x10", "5s", " 5"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIn("max-age", cc.malformed)

    def test_whitespace_around_list_element_is_allowed(self):
        self.assertEqual(parse_cache_control("max-age=5 , no-store ").max_age, 5)

    def test_empty_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=""').malformed)

    def test_missing_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age").malformed)

    def test_non_ascii_digits_are_malformed(self):
        self.assertIsNone(parse_delta_seconds("\u0665"))  # Arabic-Indic five
        self.assertIsNone(parse_delta_seconds("\uff15"))  # fullwidth five

    def test_quoted_malformed_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control('max-age="-5"').malformed)

    def test_repeated_delta_directive_is_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_malformed_request_max_stale_is_ignored(self):
        cc = parse_cache_control("max-stale=-1")
        self.assertIsNone(cc.max_stale)
        self.assertIn("max-stale", cc.malformed)

    def test_parse_delta_seconds_handles_none_and_non_strings(self):
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(12))  # type: ignore[arg-type]

    def test_malformed_age_header_makes_response_stale(self):
        age = current_age(
            {"Date": DATE, "Age": "-3"},
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(age, MAX_DELTA_SECONDS)
        result = decide_cache_action(
            request_headers={},
            response_headers={"Date": DATE, "Age": "x", "Cache-Control": "max-age=60"},
            shared=True,
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(result.action, ACTION_REVALIDATE)

    def test_malformed_expires_gives_zero_lifetime(self):
        lifetime = freshness_lifetime(
            {"Date": DATE, "Expires": "not a date"}, shared=True
        )
        self.assertEqual(lifetime, 0)


class TestFreshnessLifetimeAndAge(unittest.TestCase):
    def test_max_age_gives_lifetime(self):
        self.assertEqual(freshness_lifetime({"Cache-Control": "max-age=60"}, shared=False), 60)

    def test_expires_minus_date_gives_lifetime_without_directives(self):
        lifetime = freshness_lifetime({"Date": DATE, "Expires": EXPIRES_PLUS_100}, shared=True)
        self.assertEqual(lifetime, 100)

    def test_max_age_takes_precedence_over_expires(self):
        lifetime = freshness_lifetime(
            {"Date": DATE, "Expires": EXPIRES_PLUS_100, "Cache-Control": "max-age=7"},
            shared=True,
        )
        self.assertEqual(lifetime, 7)

    def test_no_freshness_information_gives_zero(self):
        self.assertEqual(freshness_lifetime({}, shared=True), 0)

    def test_current_age_includes_resident_time(self):
        age = current_age({"Date": DATE}, request_time=T0, response_time=T0, now=T0 + 25)
        self.assertEqual(age, 25)

    def test_current_age_uses_age_header_when_larger(self):
        age = current_age({"Date": DATE, "Age": "40"}, request_time=T0, response_time=T0, now=T0 + 5)
        self.assertEqual(age, 45)

    def test_current_age_uses_apparent_age_when_larger(self):
        age = current_age(
            {"Date": "Tue, 14 Nov 2023 22:10:00 GMT", "Age": "1"},
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(age, 200)

    def test_decide_reports_lifetime_and_age(self):
        result = decide("max-age=60", age=10)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 10)


class TestDecisions(unittest.TestCase):
    def test_fresh_response_is_stored(self):
        self.assertEqual(decide("max-age=60", age=59).action, ACTION_STORE_FRESH)

    def test_stale_response_revalidates(self):
        result = decide("max-age=60", age=60)
        self.assertEqual(result.action, ACTION_REVALIDATE)
        self.assertEqual(result.reason, "stale")

    def test_decision_is_deterministic(self):
        first = decide("max-age=60, stale-while-revalidate=5", age=62)
        second = decide("max-age=60, stale-while-revalidate=5", age=62)
        self.assertEqual(first, second)

    def test_request_max_age_forces_revalidation(self):
        result = decide("max-age=60", age=10, request_cache_control="max-age=5")
        self.assertEqual(result.action, ACTION_REVALIDATE)

    def test_request_min_fresh_not_met_revalidates(self):
        result = decide("max-age=60", age=50, request_cache_control="min-fresh=20")
        self.assertEqual(result.action, ACTION_REVALIDATE)

    def test_request_max_stale_allows_serving_stale(self):
        result = decide("max-age=60", age=70, request_cache_control="max-stale=10")
        self.assertEqual(result.action, ACTION_SERVE_STALE)

    def test_response_no_cache_revalidates_even_when_fresh(self):
        self.assertEqual(decide("max-age=60, no-cache", age=1).action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates_even_when_fresh(self):
        result = decide("max-age=60", age=1, request_cache_control="No-Cache")
        self.assertEqual(result.action, ACTION_REVALIDATE)

    def test_must_revalidate_blocks_stale_serving(self):
        result = decide("max-age=60, must-revalidate, stale-while-revalidate=100", age=61)
        self.assertEqual(result.action, ACTION_REVALIDATE)
        self.assertEqual(result.reason, "must-revalidate")

    def test_proxy_revalidate_only_applies_to_shared_cache(self):
        cc = "max-age=60, proxy-revalidate, stale-while-revalidate=100"
        self.assertEqual(decide(cc, shared=True, age=61).action, ACTION_REVALIDATE)
        self.assertEqual(decide(cc, shared=False, age=61).action, ACTION_SERVE_STALE)


class TestSharedVersusPrivate(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self):
        self.assertEqual(
            freshness_lifetime({"Cache-Control": "max-age=600, s-maxage=30"}, shared=True),
            30,
        )

    def test_private_cache_ignores_s_maxage(self):
        self.assertEqual(
            freshness_lifetime({"Cache-Control": "max-age=600, s-maxage=30"}, shared=False),
            600,
        )

    def test_shared_cache_s_maxage_decides_freshness(self):
        self.assertEqual(decide("max-age=600, s-maxage=30", age=31).action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=30", age=31, shared=False).action, ACTION_STORE_FRESH)

    def test_private_response_is_bypassed_by_shared_cache(self):
        self.assertEqual(decide("max-age=60, private", shared=True).action, ACTION_BYPASS)

    def test_private_response_is_stored_by_private_cache(self):
        self.assertEqual(decide("max-age=60, private", shared=False).action, ACTION_STORE_FRESH)

    def test_public_directive_does_not_change_shared_behaviour(self):
        self.assertEqual(decide("max-age=60, public", shared=True).action, ACTION_STORE_FRESH)


class TestSMaxAgeOverride(unittest.TestCase):
    def test_s_maxage_overrides_longer_max_age_in_shared_cache(self):
        self.assertEqual(freshness_lifetime({"Cache-Control": "s-maxage=5, max-age=500"}, shared=True), 5)

    def test_s_maxage_zero_makes_response_stale_in_shared_cache(self):
        self.assertEqual(decide("s-maxage=0, max-age=500", age=1).action, ACTION_REVALIDATE)

    def test_s_maxage_is_case_insensitive_for_override(self):
        self.assertEqual(freshness_lifetime({"Cache-Control": "S-MaxAge=4, Max-Age=400"}, shared=True), 4)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_wins_over_fresh_max_age(self):
        result = decide("no-store, max-age=600", age=1)
        self.assertEqual(result.action, ACTION_BYPASS)
        self.assertEqual(result.reason, "response no-store")

    def test_response_no_store_wins_in_private_cache(self):
        self.assertEqual(decide("no-store, max-age=600", shared=False, age=1).action, ACTION_BYPASS)

    def test_request_no_store_wins_over_fresh_response(self):
        result = decide("max-age=600", age=1, request_cache_control="no-store")
        self.assertEqual(result.action, ACTION_BYPASS)
        self.assertEqual(result.reason, "request no-store")

    def test_no_store_wins_over_stale_while_revalidate(self):
        self.assertEqual(
            decide("no-store, max-age=10, stale-while-revalidate=100", age=20).action,
            ACTION_BYPASS,
        )

    def test_no_store_wins_over_request_max_stale(self):
        self.assertEqual(
            decide("no-store, max-age=10", age=20, request_cache_control="max-stale=100").action,
            ACTION_BYPASS,
        )


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_within_window_serves_stale(self):
        result = decide("max-age=60, stale-while-revalidate=30", age=75)
        self.assertEqual(result.action, ACTION_SERVE_STALE)
        self.assertEqual(result.reason, "stale-while-revalidate window")

    def test_stale_beyond_window_revalidates(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=90).action,
            ACTION_REVALIDATE,
        )

    def test_window_boundary_is_exclusive(self):
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=90).action,
            ACTION_REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", age=89).action,
            ACTION_SERVE_STALE,
        )

    def test_without_directive_stale_always_revalidates(self):
        self.assertEqual(decide("max-age=60", age=61).action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_is_case_insensitive(self):
        self.assertEqual(
            decide("MAX-AGE=60, STALE-WHILE-REVALIDATE=30", age=70).action,
            ACTION_SERVE_STALE,
        )


class TestMalformedHeadersInDecisions(unittest.TestCase):
    def test_malformed_max_age_is_stale(self):
        result = decide("max-age=-1", age=0)
        self.assertEqual(result.action, ACTION_REVALIDATE)
        self.assertEqual(result.freshness_lifetime, 0)

    def test_malformed_max_age_does_not_crash_on_non_integer(self):
        self.assertEqual(decide("max-age=abc", age=0).action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back_to_max_age(self):
        result = decide("max-age=600, s-maxage=-5", age=1)
        self.assertEqual(result.freshness_lifetime, 0)
        self.assertEqual(result.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_is_ignored_by_private_cache(self):
        result = decide("max-age=600, s-maxage=-5", shared=False, age=1)
        self.assertEqual(result.freshness_lifetime, 600)
        self.assertEqual(result.action, ACTION_STORE_FRESH)

    def test_malformed_s_maxage_gives_zero_lifetime_with_no_max_age(self):
        self.assertEqual(
            freshness_lifetime({"Cache-Control": "s-maxage=1.5"}, shared=True), 0
        )

    def test_malformed_directive_with_swr_is_still_stale(self):
        result = decide("max-age=-1, stale-while-revalidate=30", age=10)
        self.assertEqual(result.action, ACTION_SERVE_STALE)
        self.assertEqual(result.freshness_lifetime, 0)

    def test_malformed_request_max_age_is_ignored(self):
        result = decide("max-age=60", age=10, request_cache_control="max-age=-1")
        self.assertEqual(result.action, ACTION_STORE_FRESH)

    def test_oversized_max_age_is_clamped_not_rejected(self):
        result = decide("max-age=99999999999999", age=1)
        self.assertEqual(result.freshness_lifetime, 2**31)
        self.assertEqual(result.action, ACTION_STORE_FRESH)

    def test_none_headers_do_not_crash(self):
        result = decide_cache_action(
            request_headers=None,  # type: ignore[arg-type]
            response_headers={"Cache-Control": None},  # type: ignore[dict-item]
            shared=True,
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(result.action, ACTION_REVALIDATE)


if __name__ == "__main__":
    unittest.main()
