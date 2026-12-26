import unittest

from repo_ready.http_cache_validator_d26o7b_035 import (
    BYPASS,
    DELTA_SECONDS_CAP,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    evaluate,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_http_date,
)

DATE = "Wed, 21 Oct 2015 07:28:00 GMT"
DATE_TS = parse_http_date(DATE)


class ParseDirectiveTests(unittest.TestCase):
    def test_directives_parsed_case_insensitively(self):
        cc = parse_cache_control("MAX-AGE=60, S-Maxage=120, No-Cache, NO-STORE, Private")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)
        self.assertEqual(cc.malformed, frozenset())

    def test_stale_while_revalidate_immutable_and_public_parsed(self):
        cc = parse_cache_control("Public, Immutable, Stale-While-Revalidate=30, Must-Revalidate")
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_quoted_field_list_on_flag_directive_is_accepted(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directives_and_empty_input_are_ignored(self):
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))
        cc = parse_cache_control("x-custom=1, max-age=9")
        self.assertEqual(cc.max_age, 9)
        self.assertEqual(cc.malformed, frozenset())


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed_and_gives_zero_lifetime(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0.0)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("1.5", "abc", "+5", "0x10", "12s", "1 2"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_or_empty_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age").malformed)
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=""').malformed)

    def test_quoted_digits_are_valid_but_quoted_garbage_is_not(self):
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)
        bad = parse_cache_control('max-age="-3"')
        self.assertIsNone(bad.max_age)
        self.assertIn("max-age", bad.malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0.0)

    def test_identical_duplicate_max_age_is_accepted(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_delta_seconds_above_2_pow_31_are_clamped(self):
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(DELTA_SECONDS_CAP, 2**31)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)
        self.assertEqual(parse_cache_control(f"max-age={2**31 - 1}").max_age, 2**31 - 1)

    def test_malformed_age_header_is_saturated_so_response_is_stale(self):
        self.assertEqual(parse_age_header("-4"), DELTA_SECONDS_CAP)
        self.assertEqual(parse_age_header("soon"), DELTA_SECONDS_CAP)
        self.assertIsNone(parse_age_header(None))
        age = current_age(
            date_header=DATE, age_header="-4", request_time=DATE_TS, response_time=DATE_TS, now=DATE_TS
        )
        self.assertGreaterEqual(age, DELTA_SECONDS_CAP)
        decision = decide(
            request_cache_control=None,
            response_cache_control="max-age=60",
            shared=False,
            lifetime=60.0,
            age=age,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_expires_or_date_does_not_raise(self):
        cc = parse_cache_control("")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires_header="never"), 0.0)
        self.assertIsNone(parse_http_date("2015-10-21"))
        self.assertIsNone(parse_http_date("not a date"))
        self.assertIsNone(parse_http_date(None))


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600.0)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60.0)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=-5")
        self.assertIn("s-maxage", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0.0)

    def test_malformed_s_maxage_is_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60.0)

    def test_expires_minus_date_used_without_max_age(self):
        cc = parse_cache_control("public")
        lifetime = freshness_lifetime(
            cc, shared=True, date_header=DATE, expires_header="Wed, 21 Oct 2015 07:30:00 GMT"
        )
        self.assertEqual(lifetime, 120.0)

    def test_max_age_takes_precedence_over_expires(self):
        cc = parse_cache_control("max-age=5")
        lifetime = freshness_lifetime(
            cc, shared=False, date_header=DATE, expires_header="Wed, 21 Oct 2015 09:00:00 GMT"
        )
        self.assertEqual(lifetime, 5.0)


class CurrentAgeTests(unittest.TestCase):
    def test_resident_time_adds_to_age(self):
        age = current_age(
            date_header=DATE, age_header=None, request_time=DATE_TS, response_time=DATE_TS, now=DATE_TS + 42
        )
        self.assertEqual(age, 42.0)

    def test_age_header_and_response_delay_are_counted(self):
        age = current_age(
            date_header=DATE,
            age_header="10",
            request_time=DATE_TS,
            response_time=DATE_TS + 2,
            now=DATE_TS + 2,
        )
        self.assertEqual(age, 12.0)

    def test_apparent_age_wins_when_date_is_old(self):
        age = current_age(
            date_header=DATE, age_header="1", request_time=DATE_TS + 100, response_time=DATE_TS + 100, now=DATE_TS + 100
        )
        self.assertEqual(age, 100.0)


class DecisionTests(unittest.TestCase):
    def _decide(self, response, *, shared=True, request=None, lifetime=60.0, age=0.0):
        return decide(
            request_cache_control=request,
            response_cache_control=response,
            shared=shared,
            lifetime=lifetime,
            age=age,
        )

    def test_fresh_response_is_stored_fresh(self):
        self.assertEqual(self._decide("max-age=60", age=10).action, STORE_FRESH)

    def test_stale_response_requires_revalidation(self):
        self.assertEqual(self._decide("max-age=60", age=61).action, REVALIDATE)

    def test_s_maxage_override_decides_for_shared_cache_only(self):
        # Response is stale for a private cache (max-age=60) but fresh for shared (s-maxage=600).
        shared = self._decide("max-age=60, s-maxage=600", shared=True, lifetime=600.0, age=300)
        private = self._decide("max-age=60, s-maxage=600", shared=False, lifetime=60.0, age=300)
        self.assertEqual(shared.action, STORE_FRESH)
        self.assertEqual(private.action, REVALIDATE)

    def test_no_store_in_response_wins_over_fresh_lifetime(self):
        d = self._decide("max-age=600, no-store", age=0)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_no_store_in_request_wins_over_fresh_lifetime(self):
        d = self._decide("max-age=600", request="no-store", age=0)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(d.reason, "request no-store")

    def test_no_store_wins_over_stale_while_revalidate(self):
        d = self._decide("max-age=60, stale-while-revalidate=300, no-store", age=90)
        self.assertEqual(d.action, BYPASS)

    def test_no_store_wins_over_no_cache(self):
        self.assertEqual(self._decide("no-cache, no-store").action, BYPASS)

    def test_private_response_is_bypassed_by_shared_cache_only(self):
        self.assertEqual(self._decide("private, max-age=60", shared=True, age=1).action, BYPASS)
        self.assertEqual(self._decide("private, max-age=60", shared=False, age=1).action, STORE_FRESH)

    def test_stale_while_revalidate_serves_stale_inside_window(self):
        d = self._decide("max-age=60, stale-while-revalidate=30", lifetime=60.0, age=80)
        self.assertEqual(d.action, SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self):
        d = self._decide("max-age=60, stale-while-revalidate=30", lifetime=60.0, age=91)
        self.assertEqual(d.action, REVALIDATE)

    def test_must_revalidate_disables_stale_while_revalidate(self):
        d = self._decide("max-age=60, stale-while-revalidate=30, must-revalidate", lifetime=60.0, age=70)
        self.assertEqual(d.action, REVALIDATE)

    def test_no_cache_forces_revalidation_even_when_fresh(self):
        self.assertEqual(self._decide("no-cache, max-age=60", age=0).action, REVALIDATE)

    def test_request_no_cache_forces_revalidation(self):
        self.assertEqual(self._decide("max-age=60", request="no-cache", age=0).action, REVALIDATE)

    def test_malformed_s_maxage_in_shared_cache_is_stale_even_with_max_age(self):
        cc = "max-age=60, s-maxage=bad"
        lifetime = freshness_lifetime(parse_cache_control(cc), shared=True)
        self.assertEqual(self._decide(cc, shared=True, lifetime=lifetime, age=1).action, REVALIDATE)


class EvaluateTests(unittest.TestCase):
    def test_end_to_end_shared_fresh(self):
        d = evaluate(
            request_cache_control=None,
            response_cache_control="s-maxage=100, max-age=10",
            shared=True,
            date_header=DATE,
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 50,
        )
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 100.0)
        self.assertEqual(d.current_age, 50.0)

    def test_end_to_end_private_ignores_malformed_s_maxage(self):
        d = evaluate(
            request_cache_control=None,
            response_cache_control="s-maxage=-1, max-age=100",
            shared=False,
            date_header=DATE,
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 50,
        )
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 100.0)

    def test_end_to_end_is_deterministic(self):
        kwargs = dict(
            request_cache_control="no-transform",
            response_cache_control="max-age=60, stale-while-revalidate=60",
            shared=True,
            date_header=DATE,
            age_header="30",
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 10,
        )
        self.assertEqual(evaluate(**kwargs), evaluate(**kwargs))


if __name__ == "__main__":
    unittest.main()
