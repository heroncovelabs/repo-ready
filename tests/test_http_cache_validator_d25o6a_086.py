import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d25o6a_086 import (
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
)

EMPTY = parse_cache_control(None)
T0 = 1_700_000_000.0


def http_date(ts):
    return formatdate(ts, usegmt=True)


def decide(
    response_header=None,
    *,
    shared=True,
    request_header=None,
    freshness=None,
    age=0.0,
    stored=True,
):
    response = parse_cache_control(response_header)
    if freshness is None:
        freshness = freshness_lifetime(response, shared=shared)
    return decide_cache_action(
        request=parse_cache_control(request_header),
        response=response,
        shared=shared,
        freshness=freshness,
        age=age,
        stored=stored,
    )


class ParseDirectivesTests(unittest.TestCase):
    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-Age=60, No-Cache, S-MAXAGE=30, Private")
        self.assertEqual(cc.delta("max-age"), 60)
        self.assertEqual(cc.delta("s-maxage"), 30)
        self.assertTrue(cc.has("no-cache"))
        self.assertTrue(cc.has("private"))
        self.assertFalse(cc.has("public"))

    def test_all_named_directives_are_recognised(self):
        cc = parse_cache_control(
            "max-age=1, s-maxage=2, no-cache, no-store, "
            "stale-while-revalidate=3, immutable, private, public"
        )
        for name in (
            "max-age",
            "s-maxage",
            "no-cache",
            "no-store",
            "stale-while-revalidate",
            "immutable",
            "private",
            "public",
        ):
            self.assertTrue(cc.has(name), name)
        self.assertEqual(cc.delta("stale-while-revalidate"), 3)

    def test_quoted_delta_value_is_unquoted(self):
        cc = parse_cache_control('max-age="120"')
        self.assertEqual(cc.delta("max-age"), 120)
        self.assertFalse(cc.is_malformed("max-age"))

    def test_quoted_field_list_with_comma_is_not_split(self):
        cc = parse_cache_control('private="Set-Cookie, Auth", max-age=5')
        self.assertTrue(cc.has("private"))
        self.assertEqual(cc.delta("max-age"), 5)

    def test_empty_and_none_headers_parse_to_nothing(self):
        self.assertEqual(parse_cache_control(None).directives, {})
        self.assertEqual(parse_cache_control("  ,  ").directives, {})


class DeltaSecondsTests(unittest.TestCase):
    def test_plain_digits(self):
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("  42 "), 42)
        self.assertEqual(parse_delta_seconds('"7"'), 7)

    def test_value_above_2_pow_31_counts_as_2_pow_31(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_malformed_values_are_rejected(self):
        for raw in (None, "", "   ", "-1", "+5", "1.5", "abc", "12s", "0x10", '"', '""', '"-3"', "1 2", "\u0661"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_malformed_max_age_is_stale(self):
        for header in ("max-age", "max-age=", "max-age=-5", "max-age=abc", 'max-age="x"'):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertTrue(cc.is_malformed("max-age"))
                self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        for header in ("max-age=600, s-maxage=-1", "max-age=600, s-maxage", 'max-age=600, s-maxage="1.5"'):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_s_maxage_only(self):
        cc = parse_cache_control("s-maxage=45")
        self.assertEqual(freshness_lifetime(cc, shared=True), 45)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_huge_s_maxage_is_clamped(self):
        cc = parse_cache_control("s-maxage=99999999999")
        self.assertEqual(freshness_lifetime(cc, shared=True), 2**31)

    def test_expires_used_only_without_max_age(self):
        expires = http_date(T0 + 100)
        date = http_date(T0)
        cc = parse_cache_control(None)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=expires, date=date), 100)
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=expires, date=date), 5)

    def test_invalid_expires_is_stale(self):
        cc = parse_cache_control(None)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires="not a date", date=http_date(T0)), 0)

    def test_no_freshness_information_is_stale(self):
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_age_from_date_header(self):
        age = current_age(request_time=T0 + 5, response_time=T0 + 5, now=T0 + 8, date=http_date(T0))
        self.assertEqual(age, 8)

    def test_age_header_is_used_when_larger(self):
        age = current_age(request_time=T0, response_time=T0, now=T0, date=http_date(T0), age="30")
        self.assertEqual(age, 30)

    def test_malformed_age_header_is_infinitely_old(self):
        for raw in ("-1", "soon", "1.5"):
            with self.subTest(raw=raw):
                age = current_age(request_time=T0, response_time=T0, now=T0, date=http_date(T0), age=raw)
                self.assertEqual(age, float("inf"))

    def test_missing_date_uses_response_time(self):
        age = current_age(request_time=T0, response_time=T0, now=T0 + 4)
        self.assertEqual(age, 4)

    def test_invalid_date_does_not_crash(self):
        age = current_age(request_time=T0, response_time=T0, now=T0 + 2, date="yesterday")
        self.assertEqual(age, 2)


class DecisionTests(unittest.TestCase):
    def test_fresh_response_is_stored_or_served(self):
        self.assertEqual(decide("max-age=60", age=10), STORE_FRESH)

    def test_new_fresh_response_is_stored(self):
        self.assertEqual(decide("max-age=60", stored=False), STORE_FRESH)

    def test_new_response_without_lifetime_is_not_stored(self):
        self.assertEqual(decide(None, stored=False), BYPASS)

    def test_expired_response_must_revalidate(self):
        self.assertEqual(decide("max-age=60", age=60), REVALIDATE)
        self.assertEqual(decide("max-age=60", age=500), REVALIDATE)

    def test_no_store_takes_precedence_over_everything(self):
        self.assertEqual(decide("no-store, max-age=600", age=0), BYPASS)
        self.assertEqual(decide("no-store, max-age=600", age=0, stored=False), BYPASS)
        self.assertEqual(decide("no-store, no-cache, max-age=600"), BYPASS)
        self.assertEqual(decide("max-age=600", request_header="no-store"), BYPASS)
        self.assertEqual(decide("max-age=600", request_header="No-Store", stored=False), BYPASS)

    def test_private_response_bypasses_shared_cache_only(self):
        self.assertEqual(decide("private, max-age=60", shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False), STORE_FRESH)

    def test_s_maxage_decides_shared_freshness(self):
        # max-age=600 would still be fresh at age 100, but the shared cache uses s-maxage=30.
        self.assertEqual(decide("max-age=600, s-maxage=30", shared=True, age=100), REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=30", shared=False, age=100), STORE_FRESH)

    def test_malformed_s_maxage_in_shared_cache_forces_revalidation(self):
        self.assertEqual(decide("max-age=600, s-maxage=-1", shared=True, age=0), REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=-1", shared=False, age=0), STORE_FRESH)

    def test_no_cache_forces_revalidation_even_when_fresh(self):
        self.assertEqual(decide("no-cache, max-age=600", age=0), REVALIDATE)
        self.assertEqual(decide("max-age=600", request_header="no-cache", age=0), REVALIDATE)

    def test_stale_while_revalidate_serves_stale_inside_window(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=70), SERVE_STALE)
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=89), SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=90), REVALIDATE)
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", age=500), REVALIDATE)

    def test_malformed_stale_while_revalidate_gives_no_stale_window(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=-3", age=61), REVALIDATE)
        self.assertEqual(decide("max-age=60, stale-while-revalidate", age=61), REVALIDATE)

    def test_must_revalidate_overrides_stale_while_revalidate(self):
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30, must-revalidate", age=61), REVALIDATE)

    def test_request_max_age_limits_accepted_age(self):
        self.assertEqual(decide("max-age=600", request_header="max-age=10", age=20), REVALIDATE)
        self.assertEqual(decide("max-age=600", request_header="max-age=10", age=5), STORE_FRESH)

    def test_malformed_request_max_age_revalidates(self):
        self.assertEqual(decide("max-age=600", request_header="max-age=abc", age=0), REVALIDATE)

    def test_immutable_and_public_do_not_change_decision(self):
        self.assertEqual(decide("max-age=60, immutable, public", age=10), STORE_FRESH)

    def test_decision_is_deterministic(self):
        results = {decide("max-age=60, stale-while-revalidate=30", age=75) for _ in range(5)}
        self.assertEqual(results, {SERVE_STALE})


if __name__ == "__main__":
    unittest.main()
