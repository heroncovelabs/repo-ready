import unittest

from repo_ready.http_cache_validator_d26o7a_174 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
    parse_http_date,
)

DATE = "Wed, 21 Oct 2015 07:28:00 GMT"
DATE_TS = parse_http_date(DATE)
EXPIRES = "Wed, 21 Oct 2015 08:28:00 GMT"  # one hour after DATE


def decide(
    response_cc=None,
    *,
    shared=True,
    request_cc=None,
    resident=0,
    age=None,
    date=DATE,
    expires=None,
):
    """Response received at DATE_TS; ``resident`` seconds later."""
    return decide_cache_action(
        request_cache_control=request_cc,
        response_cache_control=response_cc,
        shared=shared,
        request_time=DATE_TS,
        response_time=DATE_TS,
        now=DATE_TS + resident,
        date=date,
        expires=expires,
        age=age,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_is_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_is_parsed(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-Age=5, S-MAXAGE=7, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_is_parsed(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=20")
        self.assertEqual(cc.stale_while_revalidate, 20)

    def test_immutable_is_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_private_is_parsed(self) -> None:
        cc = parse_cache_control("private, max-age=5")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_is_parsed(self) -> None:
        cc = parse_cache_control("PUBLIC")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_must_and_proxy_revalidate_are_parsed(self) -> None:
        cc = parse_cache_control("must-revalidate, proxy-revalidate")
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)

    def test_quoted_value_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_field_list_does_not_break_splitting(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age=4')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 4)

    def test_empty_header_gives_defaults(self) -> None:
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, frozenset())


class TestDeltaSeconds(unittest.TestCase):
    def test_value_above_2_pow_31_is_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)

    def test_value_at_2_pow_31_is_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_huge_max_age_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_negative_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_non_integer_values_are_malformed(self) -> None:
        for value in ("1.5", "+3", "abc", "", "1e3", "\u0661"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_missing_value_is_malformed(self) -> None:
        self.assertTrue(parse_cache_control("max-age").is_malformed("max-age"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_cache_prefers_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_minus_date_is_used_without_max_age(self) -> None:
        cc = parse_cache_control(None)
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=DATE, expires=EXPIRES), 3600
        )

    def test_no_directive_and_no_expires_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control(None), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_is_added(self) -> None:
        self.assertEqual(
            current_age(age="100", date=DATE, request_time=DATE_TS,
                        response_time=DATE_TS, now=DATE_TS),
            100,
        )

    def test_resident_time_is_added(self) -> None:
        self.assertEqual(
            current_age(age=None, date=DATE, request_time=DATE_TS,
                        response_time=DATE_TS, now=DATE_TS + 25),
            25,
        )

    def test_malformed_age_returns_none(self) -> None:
        self.assertIsNone(
            current_age(age="-5", date=DATE, request_time=DATE_TS,
                        response_time=DATE_TS, now=DATE_TS)
        )


class TestCacheActions(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        d = decide("max-age=60", resident=10)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertFalse(d.stale)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        d = decide("max-age=60", resident=61)
        self.assertEqual(d.action, REVALIDATE)
        self.assertTrue(d.stale)

    def test_request_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("max-age=60", request_cc="no-cache").action, REVALIDATE)

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60").action, REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        d = decide("max-age=60", request_cc="max-age=5", resident=10)
        self.assertEqual(d.action, REVALIDATE)

    def test_private_response_in_private_cache_is_stored(self) -> None:
        d = decide("private, max-age=60", shared=False)
        self.assertEqual(d.action, STORE_FRESH)

    def test_private_response_in_shared_cache_is_bypassed(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)


class TestSharedVsPrivate(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_for_freshness(self) -> None:
        d = decide("max-age=10, s-maxage=300", shared=True, resident=100)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 300)

    def test_private_cache_uses_max_age_for_freshness(self) -> None:
        d = decide("max-age=10, s-maxage=300", shared=False, resident=100)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 10)


class TestSMaxageOverride(unittest.TestCase):
    def test_s_maxage_overrides_larger_max_age_in_shared_cache(self) -> None:
        d = decide("max-age=600, s-maxage=5", shared=True, resident=6)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 5)

    def test_s_maxage_is_ignored_by_private_cache(self) -> None:
        d = decide("max-age=600, s-maxage=5", shared=False, resident=6)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 600)

    def test_s_maxage_zero_overrides_max_age_in_shared_cache(self) -> None:
        d = decide("max-age=600, s-maxage=0", shared=True)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        d = decide("max-age=600, s-maxage=-1", shared=True)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_is_ignored_by_private_cache(self) -> None:
        d = decide("max-age=600, s-maxage=-1", shared=False)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 600)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self) -> None:
        d = decide("no-store, max-age=600", shared=True)
        self.assertEqual(d.action, BYPASS)

    def test_response_no_store_bypasses_in_private_cache(self) -> None:
        self.assertEqual(decide("no-store, max-age=600", shared=False).action, BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        d = decide("no-store, max-age=1, stale-while-revalidate=100", resident=5)
        self.assertEqual(d.action, BYPASS)

    def test_request_no_store_bypasses_even_when_fresh(self) -> None:
        d = decide("max-age=600", request_cc="no-store")
        self.assertEqual(d.action, BYPASS)

    def test_request_no_store_beats_response_no_cache(self) -> None:
        d = decide("no-cache, max-age=600", request_cc="no-store")
        self.assertEqual(d.action, BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_within_window_is_served_stale(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30", resident=25)
        self.assertEqual(d.action, SERVE_STALE)
        self.assertTrue(d.stale)

    def test_stale_beyond_window_revalidates(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30", resident=41)
        self.assertEqual(d.action, REVALIDATE)

    def test_window_edge_is_inclusive(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30", resident=40)
        self.assertEqual(d.action, SERVE_STALE)

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30, must-revalidate", resident=20)
        self.assertEqual(d.action, REVALIDATE)

    def test_proxy_revalidate_disables_it_in_shared_cache_only(self) -> None:
        cc = "max-age=10, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(cc, shared=True, resident=20).action, REVALIDATE)
        self.assertEqual(decide(cc, shared=False, resident=20).action, SERVE_STALE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=x", resident=20)
        self.assertEqual(d.action, REVALIDATE)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_max_age_makes_response_stale(self) -> None:
        d = decide("max-age=abc")
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertTrue(d.stale)

    def test_negative_max_age_is_rejected_without_crash(self) -> None:
        self.assertEqual(decide("max-age=-30").action, REVALIDATE)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_identical_duplicate_max_age_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=10").max_age, 10)

    def test_malformed_age_header_makes_response_stale(self) -> None:
        d = decide("max-age=600", age="1.5")
        self.assertEqual(d.action, REVALIDATE)
        self.assertIsNone(d.current_age)

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(decide("max-age=600", request_cc="max-age=x").action, REVALIDATE)

    def test_missing_expires_is_treated_as_stale(self) -> None:
        self.assertEqual(decide(None).action, REVALIDATE)

    def test_invalid_expires_is_treated_as_expired(self) -> None:
        d = decide(None, expires="not a date")
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_empty_header_values_do_not_crash(self) -> None:
        d = decide("", request_cc="", age="")
        self.assertEqual(d.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
