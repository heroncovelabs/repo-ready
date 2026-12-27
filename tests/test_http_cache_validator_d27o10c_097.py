import unittest

from repo_ready.http_cache_validator_d27o10c_097 import (
    AGE_CAP,
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_named_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, no-cache, "
            "no-store, must-revalidate, immutable, private, public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=9, No-Store, IMMUTABLE, Private")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        cc = parse_cache_control('max-age="30"')
        self.assertEqual(cc.max_age, 30)

    def test_quoted_field_list_does_not_split_on_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=10')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("community=\"UCI\", max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_none_headers_give_defaults(self) -> None:
        for header in (None, "", "   ", ",,"):
            cc = parse_cache_control(header)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)
            self.assertEqual(cc.malformed, ())

    def test_values_above_cap_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control(f"max-age={2**40}").max_age, AGE_CAP)
        self.assertEqual(parse_cache_control(f"max-age={AGE_CAP}").max_age, AGE_CAP)
        self.assertEqual(parse_cache_control(f"max-age={AGE_CAP - 1}").max_age, AGE_CAP - 1)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_non_integer_values_are_malformed(self) -> None:
        for value in ("1.5", "abc", "+5", "0x10", "1e3", " 5 5", '"-3"', '""', "١٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("s-maxage=").malformed, ("s-maxage",))

    def test_conflicting_repeated_delta_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_identical_repeated_delta_is_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_parse_delta_seconds_rejects_non_strings(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(7))
        self.assertIsNone(parse_delta_seconds(b"7"))

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        resp = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(resp, shared=False), 0)
        self.assertEqual(freshness_lifetime(resp, shared=True), 0)

    def test_malformed_max_age_response_is_stale(self) -> None:
        decision = decide(None, "max-age=abc", shared=False, current_age=0)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_malformed_age_header_counts_as_stale(self) -> None:
        age = current_age(
            request_time=100,
            response_time=100,
            now=100,
            age_header="-4",
        )
        self.assertEqual(age, AGE_CAP)
        decision = decide(None, "max-age=3600", shared=False, current_age=age)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_non_integer_age_header_does_not_crash(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age_header="soon")
        self.assertEqual(age, AGE_CAP)

    def test_garbage_header_never_raises(self) -> None:
        for header in ("=", ",=,", 'max-age="', "max-age=\"5\\\"", "\x00\xff", "=5"):
            with self.subTest(header=header):
                decision = decide(header, header, shared=True, current_age=1)
                self.assertIn(
                    decision.action,
                    (ACTION_BYPASS, ACTION_REVALIDATE, ACTION_SERVE_STALE, ACTION_STORE_FRESH),
                )


class TestSMaxAgeOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        resp = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(resp, shared=True), 100)
        self.assertEqual(freshness_lifetime(resp, shared=False), 10)

    def test_s_maxage_can_shorten_lifetime(self) -> None:
        resp = parse_cache_control("max-age=100, s-maxage=5")
        self.assertEqual(freshness_lifetime(resp, shared=True), 5)

    def test_private_cache_ignores_s_maxage(self) -> None:
        resp = parse_cache_control("s-maxage=500")
        self.assertEqual(freshness_lifetime(resp, shared=False), 0)
        decision = decide(None, "s-maxage=500", shared=False, current_age=10)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        resp = parse_cache_control("s-maxage=bogus, max-age=50")
        self.assertEqual(freshness_lifetime(resp, shared=False), 50)
        decision = decide(None, "s-maxage=bogus, max-age=50", shared=False, current_age=10)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        resp = parse_cache_control("s-maxage=-1, max-age=600")
        self.assertEqual(freshness_lifetime(resp, shared=True), 0)
        decision = decide(None, "s-maxage=-1, max-age=600", shared=True, current_age=1)
        self.assertEqual(decision.action, ACTION_REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_s_maxage_above_cap_counts_as_cap(self) -> None:
        resp = parse_cache_control(f"s-maxage={2**33}")
        self.assertEqual(freshness_lifetime(resp, shared=True), AGE_CAP)

    def test_shared_cache_uses_s_maxage_for_action(self) -> None:
        decision = decide(None, "max-age=5, s-maxage=50", shared=True, current_age=20)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 50)

    def test_private_cache_uses_max_age_for_action(self) -> None:
        decision = decide(None, "max-age=5, s-maxage=50", shared=False, current_age=20)
        self.assertEqual(decision.action, ACTION_REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 5)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_lifetime(self) -> None:
        decision = decide(None, "no-store, max-age=3600", shared=False, current_age=0)
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_response_no_store_beats_stale_while_revalidate(self) -> None:
        decision = decide(
            None,
            "no-store, max-age=10, stale-while-revalidate=100",
            shared=True,
            current_age=20,
        )
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_response(self) -> None:
        decision = decide("no-store", "max-age=3600", shared=True, current_age=0)
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        decision = decide("no-cache", "no-store, max-age=3600", shared=False, current_age=0)
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_no_store_is_case_insensitive(self) -> None:
        decision = decide(None, "NO-STORE", shared=False, current_age=0)
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_private_response_bypassed_by_shared_cache_only(self) -> None:
        self.assertEqual(
            decide(None, "private, max-age=60", shared=True, current_age=0).action,
            ACTION_BYPASS,
        )
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, current_age=0).action,
            ACTION_STORE_FRESH,
        )


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_serves_stale(self) -> None:
        decision = decide(None, "max-age=60, stale-while-revalidate=30", shared=False, current_age=75)
        self.assertEqual(decision.action, ACTION_SERVE_STALE)

    def test_window_boundary_is_exclusive(self) -> None:
        first_stale = decide(None, "max-age=60, stale-while-revalidate=30", shared=False, current_age=89)
        expired = decide(None, "max-age=60, stale-while-revalidate=30", shared=False, current_age=90)
        self.assertEqual(first_stale.action, ACTION_SERVE_STALE)
        self.assertEqual(expired.action, ACTION_REVALIDATE)

    def test_fresh_response_is_store_fresh_not_serve_stale(self) -> None:
        decision = decide(None, "max-age=60, stale-while-revalidate=30", shared=False, current_age=10)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)

    def test_must_revalidate_disables_serving_stale(self) -> None:
        decision = decide(
            None,
            "max-age=60, stale-while-revalidate=30, must-revalidate",
            shared=False,
            current_age=75,
        )
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_no_cache_disables_serving_stale(self) -> None:
        decision = decide(None, "max-age=60, stale-while-revalidate=30, no-cache", shared=False, current_age=75)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_without_swr_stale_must_revalidate(self) -> None:
        decision = decide(None, "max-age=60", shared=False, current_age=61)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_malformed_swr_does_not_serve_stale(self) -> None:
        decision = decide(None, "max-age=60, stale-while-revalidate=x", shared=False, current_age=61)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_swr_window_uses_shared_lifetime(self) -> None:
        decision = decide(None, "max-age=10, s-maxage=100, stale-while-revalidate=50", shared=True, current_age=120)
        self.assertEqual(decision.action, ACTION_SERVE_STALE)


class TestRequestDirectives(unittest.TestCase):
    def test_request_no_cache_forces_revalidation(self) -> None:
        decision = decide("no-cache", "max-age=3600", shared=True, current_age=0)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_response_no_cache_forces_revalidation(self) -> None:
        decision = decide(None, "no-cache, max-age=3600", shared=False, current_age=0)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_request_max_age_zero_forces_revalidation(self) -> None:
        decision = decide("max-age=0", "max-age=3600", shared=False, current_age=0)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_request_max_age_above_age_keeps_fresh(self) -> None:
        decision = decide("max-age=100", "max-age=3600", shared=False, current_age=10)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)

    def test_request_max_age_is_not_bypassed_by_swr(self) -> None:
        decision = decide("max-age=5", "max-age=60, stale-while-revalidate=60", shared=False, current_age=30)
        self.assertEqual(decision.action, ACTION_REVALIDATE)


class TestCurrentAge(unittest.TestCase):
    def test_no_age_header_and_no_delay(self) -> None:
        self.assertEqual(
            current_age(request_time=1000, response_time=1000, now=1000, date_value=1000),
            0,
        )

    def test_resident_time_adds_to_age(self) -> None:
        self.assertEqual(
            current_age(request_time=1000, response_time=1000, now=1042, date_value=1000),
            42,
        )

    def test_age_header_is_used(self) -> None:
        self.assertEqual(
            current_age(request_time=1000, response_time=1000, now=1000, date_value=1000, age_header="30"),
            30,
        )

    def test_apparent_age_from_clock_skew_wins_over_small_age_header(self) -> None:
        # Date says the response was made at 900, but it arrived at 1000.
        self.assertEqual(
            current_age(request_time=1000, response_time=1000, now=1000, date_value=900, age_header="5"),
            100,
        )

    def test_response_delay_counts_toward_age(self) -> None:
        self.assertEqual(
            current_age(request_time=1000, response_time=1010, now=1010, date_value=1010, age_header="0"),
            10,
        )

    def test_decide_reports_age_and_lifetime(self) -> None:
        decision = decide(None, "max-age=60", shared=False, current_age=15)
        self.assertEqual(decision.current_age, 15)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)

    def test_freshness_boundary(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, current_age=59).action, ACTION_STORE_FRESH)
        self.assertEqual(decide(None, "max-age=60", shared=False, current_age=60).action, ACTION_REVALIDATE)


if __name__ == "__main__":
    unittest.main()
