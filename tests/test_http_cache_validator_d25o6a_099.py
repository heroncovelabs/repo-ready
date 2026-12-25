import unittest

from repo_ready.http_cache_validator_d25o6a_099 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    decide_cache_action,
    current_age,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
    parse_http_date,
)

# Times are epoch seconds.  The response is stored at T0 with Date == T0.
T0 = 1_700_000_000.0
DATE = "Tue, 14 Nov 2023 22:13:20 GMT"  # == T0


def decide(
    *,
    response=None,
    request=None,
    shared=True,
    age=0,
):
    """Decide for a response stored at T0 and checked ``age`` seconds later."""
    return decide_cache_action(
        request_headers=request,
        response_headers=response,
        shared=shared,
        now=T0 + age,
        request_time=T0,
        response_time=T0,
    )


class ParseCacheControlTests(unittest.TestCase):
    def test_max_age_is_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=10, S-MAXAGE=20, Stale-While-Revalidate=30")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_no_cache_is_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("No-Cache").no_cache)

    def test_no_store_is_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("NO-STORE").no_store)

    def test_immutable_is_parsed_case_insensitively(self):
        self.assertTrue(parse_cache_control("Immutable").immutable)

    def test_private_is_parsed_case_insensitively(self):
        cc = parse_cache_control("PRIVATE")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_is_parsed_case_insensitively(self):
        cc = parse_cache_control("Public")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_must_revalidate_and_proxy_revalidate_are_parsed(self):
        cc = parse_cache_control("Must-Revalidate, PROXY-REVALIDATE")
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)

    def test_quoted_delta_seconds_are_accepted(self):
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_quoted_field_list_does_not_break_splitting(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Id", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)

    def test_unknown_directives_are_ignored(self):
        cc = parse_cache_control("x-custom=1, , =3, max-age=7")
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, frozenset())

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_absent_header_gives_empty_directives(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, frozenset())

    def test_value_above_2_31_is_clamped(self):
        self.assertEqual(
            parse_cache_control(f"max-age={2**31 + 1}").max_age, 2**31
        )
        self.assertEqual(parse_cache_control("max-age=2147483648").max_age, 2**31)

    def test_value_at_2_31_is_kept(self):
        self.assertEqual(parse_cache_control("max-age=2147483647").max_age, 2**31 - 1)
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for value in ("1.5", "abc", "1e3", "+5", "0x10", "5s", " 5 5"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_max_age_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        cc = parse_cache_control('max-age=""')
        self.assertIn("max-age", cc.malformed)

    def test_non_ascii_digits_are_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=\u0661").malformed)

    def test_negative_s_maxage_is_malformed(self):
        cc = parse_cache_control("s-maxage=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIn("s-maxage", cc.malformed)

    def test_non_integer_stale_while_revalidate_is_malformed(self):
        cc = parse_cache_control("stale-while-revalidate=soon")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIn("stale-while-revalidate", cc.malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicate_max_age_is_accepted(self):
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_age_header_is_ignored_safely(self):
        for value in ("-1", "abc", "1.5", "", "  "):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_age_header_parses_valid_values(self):
        self.assertEqual(parse_age("30"), 30)
        self.assertEqual(parse_age('"30"'), 30)
        self.assertEqual(parse_age("99999999999"), 2**31)
        self.assertIsNone(parse_age(None))

    def test_malformed_age_header_does_not_crash_decision(self):
        decision = decide(
            response={"Cache-Control": "max-age=60", "Date": DATE, "Age": "-7"},
            age=10,
        )
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.current_age, 10)

    def test_malformed_expires_means_already_expired(self):
        self.assertIsNone(parse_http_date("not a date"))
        decision = decide(
            response={"Date": DATE, "Expires": "0"},
            age=0,
        )
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_headers_never_raise(self):
        weird = [
            "",
            ",,,",
            '"unterminated',
            "max-age=\"5",
            "=",
            "max-age==5",
            "s-maxage=-0",
        ]
        for value in weird:
            with self.subTest(value=value):
                decide(response={"Cache-Control": value, "Date": DATE}, age=1)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self):
        decision = decide(
            response={"Cache-Control": "max-age=60, s-maxage=abc", "Date": DATE},
            age=1,
        )
        self.assertFalse(decision.fresh)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_max_age_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=-3")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_expires_used_when_no_max_age(self):
        cc = parse_cache_control(None)
        expires = T0 + 100
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=T0, expires=expires), 100
        )

    def test_max_age_beats_expires(self):
        cc = parse_cache_control("max-age=5")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 100), 5
        )

    def test_no_lifetime_is_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control(None), shared=True), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_age_grows_with_residence_time(self):
        age = current_age(now=T0 + 30, response_time=T0, request_time=T0, date=T0)
        self.assertEqual(age, 30)

    def test_age_header_adds_to_initial_age(self):
        age = current_age(
            now=T0 + 10, response_time=T0, request_time=T0, date=T0, age_value=20
        )
        self.assertEqual(age, 30)

    def test_apparent_age_from_old_date_is_used(self):
        age = current_age(
            now=T0, response_time=T0, request_time=T0, date=T0 - 50, age_value=5
        )
        self.assertEqual(age, 50)

    def test_missing_date_uses_response_time(self):
        age = current_age(now=T0 + 4, response_time=T0, request_time=T0)
        self.assertEqual(age, 4)


class DecisionTests(unittest.TestCase):
    def test_fresh_shared_response_is_stored_fresh(self):
        decision = decide(response={"Cache-Control": "max-age=60", "Date": DATE}, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.fresh)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_without_extras_revalidates(self):
        decision = decide(response={"Cache-Control": "max-age=60", "Date": DATE}, age=61)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.fresh)

    def test_expired_response_is_not_fresh_at_exact_lifetime(self):
        decision = decide(response={"Cache-Control": "max-age=60", "Date": DATE}, age=60)
        self.assertEqual(decision.action, REVALIDATE)

    def test_shared_cache_uses_s_maxage(self):
        response = {"Cache-Control": "max-age=10, s-maxage=100", "Date": DATE}
        self.assertEqual(decide(response=response, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(response=response, shared=False, age=50).action, REVALIDATE)

    def test_private_cache_uses_max_age_over_s_maxage(self):
        response = {"Cache-Control": "max-age=100, s-maxage=10", "Date": DATE}
        self.assertEqual(decide(response=response, shared=False, age=50).action, STORE_FRESH)
        self.assertEqual(decide(response=response, shared=True, age=50).action, REVALIDATE)

    def test_private_response_is_bypassed_by_shared_cache(self):
        decision = decide(
            response={"Cache-Control": "private, max-age=60", "Date": DATE},
            shared=True,
            age=1,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_response_is_stored_by_private_cache(self):
        decision = decide(
            response={"Cache-Control": "private, max-age=60", "Date": DATE},
            shared=False,
            age=1,
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_public_response_is_stored_by_shared_cache(self):
        decision = decide(
            response={"Cache-Control": "public, max-age=60", "Date": DATE}, age=1
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self):
        decision = decide(response={"Cache-Control": "no-cache, max-age=60", "Date": DATE}, age=1)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_forces_revalidation_of_fresh_response(self):
        decision = decide(
            response={"Cache-Control": "max-age=60", "Date": DATE},
            request={"Cache-Control": "no-cache"},
            age=1,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_smaller_than_age_revalidates(self):
        decision = decide(
            response={"Cache-Control": "max-age=60", "Date": DATE},
            request={"Cache-Control": "max-age=5"},
            age=10,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_larger_than_age_keeps_fresh(self):
        decision = decide(
            response={"Cache-Control": "max-age=60", "Date": DATE},
            request={"Cache-Control": "max-age=30"},
            age=10,
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_request_max_age_revalidates(self):
        decision = decide(
            response={"Cache-Control": "max-age=60", "Date": DATE},
            request={"Cache-Control": "max-age=-1"},
            age=1,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_fresh_response_ignores_client_reload(self):
        decision = decide(
            response={"Cache-Control": "max-age=3600, immutable", "Date": DATE},
            request={"Cache-Control": "no-cache"},
            age=10,
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_immutable_stale_response_still_revalidates(self):
        decision = decide(
            response={"Cache-Control": "max-age=60, immutable", "Date": DATE},
            age=100,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_header_names_are_case_insensitive(self):
        decision = decide(
            response={"cache-control": "MAX-AGE=60", "date": DATE},
            request={"CACHE-CONTROL": "No-Cache"},
            age=1,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_age_header_counts_toward_staleness(self):
        decision = decide(
            response={"Cache-Control": "max-age=60", "Date": DATE, "Age": "55"},
            age=10,
        )
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.current_age, 65)

    def test_missing_date_header_uses_response_time(self):
        decision = decide(response={"Cache-Control": "max-age=60"}, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.current_age, 30)

    def test_decisions_are_deterministic(self):
        response = {"Cache-Control": "max-age=60, stale-while-revalidate=30", "Date": DATE}
        first = decide(response=response, age=75)
        second = decide(response=response, age=75)
        self.assertEqual(first, second)


class NoStorePrecedenceTests(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self):
        decision = decide(
            response={"Cache-Control": "no-store, max-age=600", "Date": DATE},
            age=1,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses_even_when_fresh(self):
        decision = decide(
            response={"Cache-Control": "max-age=600", "Date": DATE},
            request={"Cache-Control": "no-store"},
            age=1,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_no_store_beats_stale_while_revalidate(self):
        decision = decide(
            response={
                "Cache-Control": "no-store, max-age=10, stale-while-revalidate=600",
                "Date": DATE,
            },
            age=20,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_no_store_beats_immutable_and_private_cache(self):
        decision = decide(
            response={"Cache-Control": "no-store, immutable, max-age=600", "Date": DATE},
            shared=False,
            request={"Cache-Control": "no-cache"},
            age=1,
        )
        self.assertEqual(decision.action, BYPASS)


class StaleWhileRevalidateTests(unittest.TestCase):
    RESPONSE = {"Cache-Control": "max-age=60, stale-while-revalidate=30", "Date": DATE}

    def test_stale_within_window_is_served_stale(self):
        decision = decide(response=self.RESPONSE, age=75)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertFalse(decision.fresh)

    def test_stale_at_window_edge_revalidates(self):
        # Age 90 is lifetime + window; the window is exclusive.
        decision = decide(response=self.RESPONSE, age=90)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_just_inside_window_is_served_stale(self):
        decision = decide(response=self.RESPONSE, age=89)
        self.assertEqual(decision.action, SERVE_STALE)

    def test_must_revalidate_disables_stale_while_revalidate(self):
        decision = decide(
            response={
                "Cache-Control": "max-age=60, stale-while-revalidate=30, must-revalidate",
                "Date": DATE,
            },
            age=75,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_proxy_revalidate_disables_window_only_in_shared_cache(self):
        response = {
            "Cache-Control": "max-age=60, stale-while-revalidate=30, proxy-revalidate",
            "Date": DATE,
        }
        self.assertEqual(decide(response=response, shared=True, age=75).action, REVALIDATE)
        self.assertEqual(decide(response=response, shared=False, age=75).action, SERVE_STALE)

    def test_no_cache_disables_stale_while_revalidate(self):
        decision = decide(
            response={
                "Cache-Control": "no-cache, max-age=60, stale-while-revalidate=30",
                "Date": DATE,
            },
            age=75,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_gives_no_window(self):
        decision = decide(
            response={
                "Cache-Control": "max-age=60, stale-while-revalidate=-30",
                "Date": DATE,
            },
            age=61,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_does_not_apply_to_no_store(self):
        decision = decide(
            response={
                "Cache-Control": "no-store, max-age=60, stale-while-revalidate=30",
                "Date": DATE,
            },
            age=75,
        )
        self.assertEqual(decision.action, BYPASS)


class SharedVersusPrivateTests(unittest.TestCase):
    def test_s_maxage_stale_in_shared_is_still_fresh_in_private_cache(self):
        response = {"Cache-Control": "max-age=300, s-maxage=10", "Date": DATE}
        shared = decide(response=response, shared=True, age=20)
        private = decide(response=response, shared=False, age=20)
        self.assertEqual(shared.action, REVALIDATE)
        self.assertEqual(private.action, STORE_FRESH)

    def test_malformed_s_maxage_in_private_cache_uses_max_age(self):
        response = {"Cache-Control": "max-age=300, s-maxage=oops", "Date": DATE}
        self.assertEqual(decide(response=response, shared=False, age=20).action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
