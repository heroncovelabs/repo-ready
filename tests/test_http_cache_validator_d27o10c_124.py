import email.utils
import unittest

from repo_ready.http_cache_validator_d27o10c_124 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    evaluate_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000.0  # request and response time (epoch seconds)


def http_date(epoch: float) -> str:
    return email.utils.formatdate(epoch, usegmt=True)


def decide(
    resp: str | None,
    *,
    shared: bool = True,
    req: str | None = None,
    age_seconds: float = 0,
    date_offset: float = 0,
    validator: bool = True,
    age: str | None = None,
):
    """Decide with the response received at T0 and checked at T0+age_seconds."""
    return evaluate_cache_action(
        req,
        resp,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + age_seconds,
        date=http_date(T0 + date_offset),
        age=age,
        has_validator=validator,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self):
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self):
        self.assertEqual(parse_cache_control("s-maxage=120").s_maxage, 120)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_no_cache_flag(self):
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_flag(self):
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_immutable_flag(self):
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_private_and_public_flags(self):
        self.assertTrue(parse_cache_control("private").private)
        self.assertTrue(parse_cache_control("public").public)
        self.assertFalse(parse_cache_control("public").private)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Cache, NO-STORE, Private, IMMUTABLE")
        self.assertEqual((cc.max_age, cc.s_maxage), (5, 7))
        self.assertTrue(cc.no_cache and cc.no_store and cc.private and cc.immutable)

    def test_quoted_delta_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_quoted_field_list_on_no_cache_is_a_flag(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_headers_as_list_are_joined(self):
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_unknown_directives_recorded_not_fatal(self):
        cc = parse_cache_control("X-Custom=1, max-age=3")
        self.assertEqual(cc.unknown, ("x-custom",))
        self.assertEqual(cc.max_age, 3)

    def test_empty_and_none_headers(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_value_above_2_31_clamped(self):
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)

    def test_value_at_2_31_kept(self):
        self.assertEqual(parse_delta_seconds("2147483647"), 2147483647)


class TestMalformedDirectives(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_negative_s_maxage_is_malformed(self):
        cc = parse_cache_control("s-maxage=-5")
        self.assertIn("s-maxage", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("1.5", "+5", "0x10", "ten", "1e3", "", "5s", "\u0663"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIn("max-age", cc.malformed)
                self.assertIsNone(cc.max_age)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        self.assertTrue(cc.has("max-age"))

    def test_quoted_non_digits_malformed(self):
        self.assertIn("max-age", parse_cache_control('max-age="-3"').malformed)
        self.assertIn("max-age", parse_cache_control('max-age="abc"').malformed)

    def test_conflicting_repeats_are_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_repeats_are_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_malformed_value_is_not_revived_by_later_valid_value(self):
        cc = parse_cache_control("max-age=-1, max-age=50")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_parse_delta_seconds_returns_none_for_bad_input(self):
        for raw in (None, "", "-1", "1.0", " ", '"', "--2"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_malformed_age_header_counts_as_stale(self):
        for raw in ("-4", "x", "1.5"):
            with self.subTest(raw=raw):
                result = decide("max-age=600", age=raw)
                self.assertEqual(result.current_age, MAX_DELTA_SECONDS)
                self.assertEqual(result.action, "revalidate")

    def test_malformed_headers_do_not_crash(self):
        garbage = [
            ",,,", "=", "max-age=", "max-age==5", '"', 'max-age="5', "no-cache=",
            "max-age=5, , s-maxage=", "\x00\xff", "stale-while-revalidate=-1",
        ]
        for header in garbage:
            with self.subTest(header=header):
                parse_cache_control(header)
                decide(header)
                decide("max-age=10", req=header)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_s_maxage_overrides_max_age(self):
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

    def test_shared_s_maxage_zero_does_not_fall_back(self):
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_without_s_maxage_uses_max_age(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_malformed_max_age_gives_zero(self):
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directives_gives_zero(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_clamped_lifetime(self):
        cc = parse_cache_control("max-age=4294967296")
        self.assertEqual(freshness_lifetime(cc, shared=False), 2**31)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_counts(self):
        age = current_age(date=http_date(T0), age="30", request_time=T0, response_time=T0, now=T0)
        self.assertEqual(age, 30)

    def test_resident_time_added(self):
        age = current_age(date=http_date(T0), age=None, request_time=T0, response_time=T0, now=T0 + 12)
        self.assertEqual(age, 12)

    def test_apparent_age_from_date_skew(self):
        # Date is 50s before the response arrived: apparent age 50.
        age = current_age(date=http_date(T0 - 50), age=None, request_time=T0, response_time=T0, now=T0)
        self.assertEqual(age, 50)

    def test_missing_or_invalid_date_uses_response_time(self):
        for date in (None, "", "yesterday-ish"):
            with self.subTest(date=date):
                self.assertEqual(
                    current_age(date=date, age=None, request_time=T0, response_time=T0, now=T0 + 3),
                    3,
                )

    def test_age_header_larger_than_apparent_age_wins(self):
        age = current_age(date=http_date(T0), age="100", request_time=T0, response_time=T0, now=T0 + 5)
        self.assertEqual(age, 105)


class TestCacheActions(unittest.TestCase):
    # C2: deterministic actions for shared vs private caches.
    def test_fresh_response_stored(self):
        self.assertEqual(decide("max-age=60", age_seconds=10).action, "store_fresh")

    def test_stale_without_swr_revalidates(self):
        self.assertEqual(decide("max-age=60", age_seconds=61).action, "revalidate")

    def test_stale_without_validator_bypasses(self):
        self.assertEqual(decide("max-age=60", age_seconds=61, validator=False).action, "bypass")

    def test_age_equal_to_lifetime_is_stale(self):
        self.assertEqual(decide("max-age=60", age_seconds=60).action, "revalidate")

    def test_shared_uses_s_maxage_for_freshness(self):
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(decide(resp, shared=True, age_seconds=50).action, "store_fresh")
        self.assertEqual(decide(resp, shared=False, age_seconds=50).action, "revalidate")

    def test_shared_private_response_bypassed_but_private_cache_stores(self):
        self.assertEqual(decide("private, max-age=60", shared=True).action, "bypass")
        self.assertEqual(decide("private, max-age=60", shared=False).action, "store_fresh")

    def test_public_response_stored_by_shared_cache(self):
        self.assertEqual(decide("public, max-age=60", shared=True).action, "store_fresh")

    def test_request_max_age_reduces_freshness(self):
        self.assertEqual(decide("max-age=600", req="max-age=5", age_seconds=10).action, "revalidate")

    def test_request_max_age_cannot_extend_freshness(self):
        self.assertEqual(decide("max-age=10", req="max-age=600", age_seconds=20).action, "revalidate")

    def test_request_malformed_max_age_forces_revalidation(self):
        self.assertEqual(decide("max-age=600", req="max-age=-1").action, "revalidate")

    def test_request_no_cache_revalidates_fresh_response(self):
        self.assertEqual(decide("max-age=600", req="no-cache").action, "revalidate")

    def test_response_no_cache_revalidates_fresh_response(self):
        self.assertEqual(decide("no-cache, max-age=600").action, "revalidate")

    def test_no_cache_without_validator_bypasses(self):
        self.assertEqual(decide("no-cache, max-age=600", validator=False).action, "bypass")

    def test_decision_reports_lifetime_and_age(self):
        result = decide("max-age=60", age_seconds=7)
        self.assertEqual((result.freshness_lifetime, result.current_age), (60, 7))


class TestNoStorePrecedence(unittest.TestCase):
    # C4: no-store wins over every freshness signal.
    def test_response_no_store_beats_fresh_max_age(self):
        result = decide("no-store, max-age=600", age_seconds=1)
        self.assertEqual(result.action, "bypass")
        self.assertIn("response no-store", result.reason)

    def test_response_no_store_beats_stale_while_revalidate(self):
        self.assertEqual(
            decide("no-store, max-age=10, stale-while-revalidate=600", age_seconds=20).action,
            "bypass",
        )

    def test_response_no_store_beats_no_cache_and_validator(self):
        self.assertEqual(decide("no-store, no-cache, max-age=10").action, "bypass")

    def test_request_no_store_beats_fresh_response(self):
        result = decide("max-age=600", req="no-store", age_seconds=1)
        self.assertEqual(result.action, "bypass")
        self.assertIn("request no-store", result.reason)

    def test_request_no_store_beats_serve_stale(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=600", req="no-store", age_seconds=15).action,
            "bypass",
        )

    def test_no_store_in_private_cache_still_bypasses(self):
        self.assertEqual(decide("no-store, max-age=600", shared=False).action, "bypass")


class TestStaleWhileRevalidate(unittest.TestCase):
    # C4: stale-while-revalidate window behaviour.
    def test_stale_within_window_serves_stale(self):
        result = decide("max-age=10, stale-while-revalidate=30", age_seconds=25)
        self.assertEqual(result.action, "serve_stale")
        self.assertEqual((result.freshness_lifetime, result.current_age), (10, 25))

    def test_window_edge_still_serves_stale(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=30", age_seconds=40).action,
            "serve_stale",
        )

    def test_beyond_window_revalidates(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=30", age_seconds=41).action,
            "revalidate",
        )

    def test_swr_without_validator_still_serves_stale_in_window(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=30", age_seconds=20, validator=False).action,
            "serve_stale",
        )

    def test_must_revalidate_disables_swr(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=30, must-revalidate", age_seconds=20).action,
            "revalidate",
        )

    def test_shared_proxy_revalidate_disables_swr(self):
        resp = "max-age=10, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(resp, shared=True, age_seconds=20).action, "revalidate")
        self.assertEqual(decide(resp, shared=False, age_seconds=20).action, "serve_stale")

    def test_shared_s_maxage_disables_swr(self):
        resp = "s-maxage=10, stale-while-revalidate=30"
        self.assertEqual(decide(resp, shared=True, age_seconds=20).action, "revalidate")

    def test_malformed_swr_gives_no_window(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=-5", age_seconds=11).action,
            "revalidate",
        )

    def test_swr_does_not_apply_to_fresh_response(self):
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=30", age_seconds=5).action,
            "store_fresh",
        )


class TestMalformedFreshnessDecisions(unittest.TestCase):
    # C3 / C4: malformed freshness directives make the response stale.
    def test_shared_malformed_s_maxage_is_stale_even_with_max_age(self):
        result = decide("max-age=600, s-maxage=-1", shared=True, age_seconds=1)
        self.assertEqual(result.freshness_lifetime, 0)
        self.assertEqual(result.action, "revalidate")

    def test_private_malformed_s_maxage_uses_max_age(self):
        result = decide("max-age=600, s-maxage=-1", shared=False, age_seconds=1)
        self.assertEqual(result.action, "store_fresh")

    def test_shared_malformed_s_maxage_disables_swr_window(self):
        # Lifetime is 0 (no fallback to max-age). An s-maxage in a shared cache
        # implies proxy-revalidate, so the stale-while-revalidate window is off.
        result = decide(
            "max-age=600, s-maxage=x, stale-while-revalidate=30",
            shared=True,
            age_seconds=1,
        )
        self.assertEqual(result.freshness_lifetime, 0)
        self.assertEqual(result.action, "revalidate")

    def test_private_malformed_s_maxage_keeps_swr_window(self):
        result = decide(
            "max-age=10, s-maxage=x, stale-while-revalidate=30",
            shared=False,
            age_seconds=11,
        )
        self.assertEqual(result.freshness_lifetime, 10)
        self.assertEqual(result.action, "serve_stale")

    def test_malformed_max_age_is_stale_in_private_cache(self):
        self.assertEqual(decide("max-age=-1", shared=False, age_seconds=0).action, "revalidate")

    def test_malformed_max_age_without_validator_bypasses(self):
        self.assertEqual(
            decide("max-age=oops", shared=False, validator=False).action,
            "bypass",
        )


class TestDecisionDeterminism(unittest.TestCase):
    def test_same_inputs_same_output(self):
        a = decide("max-age=10, stale-while-revalidate=30", age_seconds=20)
        b = decide("max-age=10, stale-while-revalidate=30", age_seconds=20)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
