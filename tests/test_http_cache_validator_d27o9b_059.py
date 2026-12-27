import unittest

from repo_ready.http_cache_validator_d27o9b_059 import (
    MAX_DELTA_SECONDS,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000.0  # request and response time
DATE = "Tue, 14 Nov 2023 22:13:20 GMT"  # epoch 1700000000


def _decide(resp, *, shared=True, req=None, now=None, age=None, date=DATE):
    return decide(
        request_cache_control=req,
        response_cache_control=resp,
        shared=shared,
        age_header=age,
        date_header=date,
        request_time=T0,
        response_time=T0,
        now=T0 if now is None else now,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=30, S-MaxAge=40, NO-Cache, No-Store")
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.s_maxage, 40)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_s_maxage_parsed(self):
        cc = parse_cache_control("s-maxage=120")
        self.assertEqual(cc.s_maxage, 120)
        self.assertIsNone(cc.max_age)

    def test_no_cache_and_no_store_parsed(self):
        cc = parse_cache_control("no-cache")
        self.assertTrue(cc.no_cache)
        self.assertFalse(cc.no_store)
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_parsed(self):
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)

    def test_private_and_public_parsed(self):
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertFalse(parse_cache_control("PRIVATE").public)
        self.assertTrue(parse_cache_control("public").public)

    def test_quoted_field_list_does_not_split_on_inner_comma(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_multiple_header_values_combined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_duplicate_identical_directive_is_fine(self):
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_duplicate_conflicting_directive_is_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=50")
        self.assertIn("max-age", cc.malformed)

    def test_none_header_gives_empty_record(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, frozenset())


class TestMalformedAndAgeValues(unittest.TestCase):
    def test_negative_max_age_is_malformed_and_not_a_number(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.max_age_malformed)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for value in ("1.5", "abc", "1e3", "0x10", "", '""', "+5"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertTrue(cc.max_age_malformed)
                self.assertIsNone(cc.max_age)

    def test_missing_value_for_max_age_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertTrue(cc.max_age_malformed)

    def test_quoted_digits_are_accepted(self):
        self.assertEqual(parse_delta_seconds('"42"'), 42)
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_delta_above_2_31_is_clamped(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1000)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("99999999999999999999999"), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_malformed_age_header_is_rejected_without_crashing(self):
        for value in ("-5", "soon", "1.0", None, ""):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))
                age = current_age(
                    age_header=value,
                    date_header=DATE,
                    request_time=T0,
                    response_time=T0,
                    now=T0,
                )
                if value is None:
                    self.assertEqual(age, 0)
                else:
                    self.assertEqual(age, MAX_DELTA_SECONDS)

    def test_malformed_age_makes_fresh_response_stale(self):
        d = _decide("max-age=3600", age="-1")
        self.assertEqual(d.action, "revalidate")
        self.assertTrue(d.stale)

    def test_malformed_directive_does_not_crash_on_garbage(self):
        cc = parse_cache_control("@@@, =5, max-age=, , ,")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.max_age_malformed)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_cache_prefers_s_maxage_over_max_age(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_missing_s_maxage_uses_max_age(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_no_freshness_directive_means_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_current_age_adds_resident_time(self):
        age = current_age(
            age_header=None,
            date_header=DATE,
            request_time=T0,
            response_time=T0,
            now=T0 + 25,
        )
        self.assertEqual(age, 25)

    def test_current_age_uses_age_header(self):
        age = current_age(
            age_header="100",
            date_header=DATE,
            request_time=T0,
            response_time=T0,
            now=T0 + 5,
        )
        self.assertEqual(age, 105)

    def test_current_age_uses_apparent_age_when_date_is_old(self):
        age = current_age(
            age_header="10",
            date_header=DATE,
            request_time=T0 + 300,
            response_time=T0 + 300,
            now=T0 + 300,
        )
        self.assertEqual(age, 300)


class TestDecisions(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self):
        d = _decide("max-age=60", now=T0 + 10)
        self.assertEqual(d.action, "store_fresh")
        self.assertFalse(d.stale)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_stale_response_must_revalidate(self):
        d = _decide("max-age=60", now=T0 + 120)
        self.assertEqual(d.action, "revalidate")
        self.assertTrue(d.stale)

    def test_s_maxage_override_in_shared_cache(self):
        # max-age would be stale at 120s, but s-maxage=600 keeps it fresh.
        self.assertEqual(
            _decide("max-age=60, s-maxage=600", shared=True, now=T0 + 120).action,
            "store_fresh",
        )
        # The private cache ignores s-maxage, so the same response is stale.
        self.assertEqual(
            _decide("max-age=60, s-maxage=600", shared=False, now=T0 + 120).action,
            "revalidate",
        )

    def test_shared_malformed_s_maxage_is_stale_even_with_max_age(self):
        d = _decide("max-age=60, s-maxage=abc", shared=True, now=T0 + 1)
        self.assertEqual(d.action, "revalidate")
        self.assertTrue(d.stale)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_private_cache_ignores_malformed_s_maxage(self):
        d = _decide("max-age=60, s-maxage=abc", shared=False, now=T0 + 1)
        self.assertEqual(d.action, "store_fresh")

    def test_response_no_store_wins_over_fresh_max_age(self):
        d = _decide("max-age=600, no-store", now=T0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_wins_over_fresh_max_age(self):
        d = _decide("max-age=600", req="no-store", shared=False, now=T0)
        self.assertEqual(d.action, "bypass")

    def test_no_store_precedes_no_cache(self):
        d = _decide("no-cache, no-store", now=T0)
        self.assertEqual(d.action, "bypass")

    def test_private_response_bypassed_by_shared_cache_only(self):
        self.assertEqual(_decide("max-age=60, private", shared=True).action, "bypass")
        self.assertEqual(_decide("max-age=60, private", shared=False).action, "store_fresh")

    def test_response_no_cache_forces_revalidation_even_when_fresh(self):
        d = _decide("max-age=600, no-cache", now=T0)
        self.assertEqual(d.action, "revalidate")
        self.assertFalse(d.stale)

    def test_request_no_cache_forces_revalidation(self):
        self.assertEqual(_decide("max-age=600", req="no-cache", now=T0).action, "revalidate")

    def test_stale_while_revalidate_serves_stale_within_window(self):
        d = _decide("max-age=60, stale-while-revalidate=30", now=T0 + 80)
        self.assertEqual(d.action, "serve_stale")
        self.assertTrue(d.stale)

    def test_stale_while_revalidate_window_expires(self):
        d = _decide("max-age=60, stale-while-revalidate=30", now=T0 + 91)
        self.assertEqual(d.action, "revalidate")

    def test_stale_while_revalidate_blocked_by_must_revalidate(self):
        d = _decide("max-age=60, stale-while-revalidate=30, must-revalidate", now=T0 + 80)
        self.assertEqual(d.action, "revalidate")

    def test_malformed_stale_while_revalidate_gives_no_window(self):
        d = _decide("max-age=60, stale-while-revalidate=-3", now=T0 + 61)
        self.assertEqual(d.action, "revalidate")

    def test_request_max_age_limits_fresh_response(self):
        d = _decide("max-age=600", req="max-age=5", now=T0 + 10)
        self.assertEqual(d.action, "revalidate")

    def test_immutable_fresh_response_is_stored_fresh(self):
        d = _decide("max-age=31536000, immutable", now=T0 + 10)
        self.assertEqual(d.action, "store_fresh")

    def test_decision_is_deterministic(self):
        first = _decide("max-age=60, stale-while-revalidate=30", now=T0 + 80)
        second = _decide("max-age=60, stale-while-revalidate=30", now=T0 + 80)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
