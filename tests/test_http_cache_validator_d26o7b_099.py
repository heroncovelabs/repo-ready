import unittest

from repo_ready.http_cache_validator_d26o7b_099 import (
    ACTIONS,
    DELTA_SECONDS_MAX,
    CacheControl,
    current_age,
    evaluate_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1000.0


def decide(request=None, response=None, *, shared=True, now=T0, **kwargs):
    """Evaluate a response stored at T0 and looked up at ``now``."""
    return evaluate_cache_action(
        request,
        response,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=now,
        **kwargs,
    )


class TestParseDirectives(unittest.TestCase):
    def test_age_directives_are_parsed(self):
        cc = parse_cache_control("max-age=60, s-maxage=120, stale-while-revalidate=30")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertEqual(cc.malformed, ())

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-Age=5, S-MAXAGE=7, No-Cache, NO-STORE, Stale-While-Revalidate=9")
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (5, 7, 9))
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_no_cache_flag(self):
        self.assertTrue(parse_cache_control("no-cache").no_cache)
        self.assertFalse(parse_cache_control("max-age=1").no_cache)

    def test_no_store_flag(self):
        self.assertTrue(parse_cache_control("no-store").no_store)
        self.assertFalse(parse_cache_control("no-cache").no_store)

    def test_stale_while_revalidate_value(self):
        self.assertEqual(parse_cache_control("stale-while-revalidate=45").stale_while_revalidate, 45)

    def test_immutable_flag(self):
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)
        self.assertFalse(parse_cache_control("max-age=31536000").immutable)

    def test_private_flag(self):
        cc = parse_cache_control("PRIVATE, max-age=10")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_flag(self):
        cc = parse_cache_control("public")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_must_and_proxy_revalidate_flags(self):
        cc = parse_cache_control("must-revalidate, proxy-revalidate")
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)

    def test_quoted_delta_seconds_are_accepted(self):
        cc = parse_cache_control('max-age="60", s-maxage="90"')
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 90))
        self.assertEqual(cc.malformed, ())

    def test_field_list_argument_keeps_flag(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", max-age=3')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.unknown, ())

    def test_multiple_header_lines_are_combined(self):
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_unknown_directives_are_reported(self):
        cc = parse_cache_control("no-transform, max-age=4, Foo")
        self.assertEqual(cc.unknown, ("no-transform", "foo"))
        self.assertEqual(cc.max_age, 4)

    def test_none_and_empty_header_give_defaults(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_duplicate_equal_values_are_accepted(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())


class TestDeltaSeconds(unittest.TestCase):
    def test_digits_are_parsed(self):
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("0060"), 60)

    def test_value_above_2_pow_31_counts_as_2_pow_31(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), DELTA_SECONDS_MAX)
        self.assertEqual(parse_delta_seconds("9" * 400), DELTA_SECONDS_MAX)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_value_above_2_pow_31_is_not_malformed(self):
        cc = parse_cache_control("max-age=99999999999")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(cc.malformed, ())

    def test_negative_value_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_non_integer_value_is_malformed(self):
        for raw in ("1.5", "abc", "+5", "0x10", "1e3", " 5", "\u0663"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self):
        for header in ("max-age", "max-age=", 'max-age=""'):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_quoted_non_digits_are_malformed(self):
        cc = parse_cache_control('s-maxage="ten"')
        self.assertIn("s-maxage", cc.malformed)
        self.assertIsNone(cc.s_maxage)

    def test_conflicting_duplicate_values_are_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_one_malformed_duplicate_makes_directive_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=-3")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_malformed_stale_while_revalidate_is_reported(self):
        cc = parse_cache_control("stale-while-revalidate=-5")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("stale-while-revalidate",))

    def test_garbage_input_never_raises(self):
        for header in ("", ",,,", "=", '"', "max-age=\"", "no-store=\"x", "\x00=\xff", ";;"):
            with self.subTest(header=header):
                parse_cache_control(header)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds('"'))
        self.assertIsNone(parse_age_header(None))

    def test_age_header_parsing(self):
        self.assertEqual(parse_age_header(" 12 "), 12)
        self.assertEqual(parse_age_header("99999999999"), 2**31)
        self.assertIsNone(parse_age_header("-1"))
        self.assertIsNone(parse_age_header("2s"))
        self.assertIsNone(parse_age_header(""))


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_is_used_by_private_cache(self):
        self.assertEqual(freshness_lifetime("max-age=60", shared=False), 60)

    def test_max_age_is_used_by_shared_cache(self):
        self.assertEqual(freshness_lifetime("max-age=60", shared=True), 60)

    def test_no_freshness_information_gives_zero(self):
        self.assertEqual(freshness_lifetime("public", shared=True), 0)
        self.assertEqual(freshness_lifetime(None, shared=False), 0)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)

    def test_s_maxage_zero_overrides_max_age_in_shared_cache(self):
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=0", shared=True), 0)

    def test_private_cache_ignores_s_maxage(self):
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)
        self.assertEqual(freshness_lifetime("s-maxage=600", shared=False), 0)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self):
        self.assertIsNone(freshness_lifetime("max-age=60, s-maxage=-1", shared=True))
        self.assertIsNone(freshness_lifetime("max-age=60, s-maxage", shared=True))

    def test_malformed_s_maxage_is_ignored_by_private_cache(self):
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=False), 60)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=oops", shared=False), 60)

    def test_malformed_max_age_gives_none(self):
        self.assertIsNone(freshness_lifetime("max-age=x", shared=False))

    def test_valid_s_maxage_hides_malformed_max_age_in_shared_cache(self):
        self.assertEqual(freshness_lifetime("max-age=x, s-maxage=30", shared=True), 30)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self):
        self.assertEqual(current_age(request_time=0, response_time=0, now=25), 25)

    def test_age_header_is_added(self):
        self.assertEqual(current_age(request_time=0, response_time=0, now=10, age_value=30), 40)

    def test_apparent_age_from_date_header(self):
        # Response dated 100 s before it arrived: apparent age 100 wins over Age 5.
        self.assertEqual(
            current_age(request_time=0, response_time=0, now=0, age_value=5, date_value=-100),
            100,
        )

    def test_response_delay_counts_towards_age(self):
        # Age 5 plus a 2 s transit delay, with no Date header.
        self.assertEqual(
            current_age(request_time=0, response_time=2, now=2, age_value=5),
            7,
        )


class TestCacheActions(unittest.TestCase):
    def test_actions_are_the_documented_four(self):
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_fresh_response_is_stored_fresh(self):
        d = decide(response="max-age=60", now=T0 + 59)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 59)

    def test_age_equal_to_lifetime_is_stale(self):
        self.assertEqual(decide(response="max-age=60", now=T0 + 60).action, "revalidate")

    def test_stale_response_is_revalidated(self):
        self.assertEqual(decide(response="max-age=60", now=T0 + 90).action, "revalidate")

    def test_response_without_freshness_is_revalidated(self):
        self.assertEqual(decide(response="public", now=T0).action, "revalidate")

    def test_decisions_are_deterministic(self):
        first = decide(response="max-age=60", now=T0 + 10)
        second = decide(response="max-age=60", now=T0 + 10)
        self.assertEqual(first, second)

    def test_shared_and_private_caches_differ_on_s_maxage(self):
        response = "max-age=10, s-maxage=100"
        now = T0 + 50
        self.assertEqual(decide(response=response, shared=True, now=now).action, "store_fresh")
        self.assertEqual(decide(response=response, shared=False, now=now).action, "revalidate")

    def test_private_response_is_bypassed_by_shared_cache_only(self):
        self.assertEqual(decide(response="private, max-age=60", shared=True).action, "bypass")
        self.assertEqual(decide(response="private, max-age=60", shared=False).action, "store_fresh")

    def test_request_max_age_limits_freshness(self):
        self.assertEqual(decide("max-age=5", "max-age=60", now=T0 + 10).action, "revalidate")
        self.assertEqual(decide("max-age=30", "max-age=60", now=T0 + 10).action, "store_fresh")

    def test_malformed_request_max_age_forces_revalidation(self):
        self.assertEqual(decide("max-age=-1", "max-age=60").action, "revalidate")

    def test_request_no_cache_forces_revalidation(self):
        self.assertEqual(decide("no-cache", "max-age=60").action, "revalidate")

    def test_response_no_cache_forces_revalidation(self):
        self.assertEqual(decide(response="no-cache, max-age=60").action, "revalidate")

    def test_stale_must_revalidate_response_is_not_served_stale(self):
        d = decide(response="max-age=10, stale-while-revalidate=60, must-revalidate", now=T0 + 20)
        self.assertEqual(d.action, "revalidate")

    def test_proxy_revalidate_applies_only_to_shared_cache(self):
        response = "max-age=10, stale-while-revalidate=60, proxy-revalidate"
        self.assertEqual(decide(response=response, shared=True, now=T0 + 20).action, "revalidate")
        self.assertEqual(decide(response=response, shared=False, now=T0 + 20).action, "serve_stale")

    def test_malformed_age_header_makes_response_stale(self):
        d = decide(response="max-age=60", now=T0 + 1, age_header="-4")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.current_age, DELTA_SECONDS_MAX + 1)

    def test_age_header_counts_towards_freshness(self):
        self.assertEqual(decide(response="max-age=60", now=T0, age_header="45").action, "store_fresh")
        self.assertEqual(decide(response="max-age=60", now=T0, age_header="61").action, "revalidate")


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_max_age(self):
        d = decide(response="no-store, max-age=600", now=T0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_beats_fresh_response(self):
        d = decide(request="no-store", response="max-age=600", now=T0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "request no-store")

    def test_no_store_beats_stale_while_revalidate(self):
        response = "no-store, max-age=10, stale-while-revalidate=600"
        self.assertEqual(decide(response=response, now=T0 + 20).action, "bypass")

    def test_no_store_beats_no_cache(self):
        self.assertEqual(decide(request="no-cache", response="no-store").action, "bypass")

    def test_no_store_bypasses_private_cache_too(self):
        self.assertEqual(decide(response="no-store, max-age=60", shared=False).action, "bypass")


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_is_served_stale(self):
        d = decide(response="max-age=10, stale-while-revalidate=60", now=T0 + 30)
        self.assertEqual(d.action, "serve_stale")
        self.assertEqual(d.freshness_lifetime, 10)

    def test_window_is_open_at_lifetime_plus_swr_minus_one(self):
        d = decide(response="max-age=10, stale-while-revalidate=60", now=T0 + 69)
        self.assertEqual(d.action, "serve_stale")

    def test_stale_at_end_of_window_is_revalidated(self):
        d = decide(response="max-age=10, stale-while-revalidate=60", now=T0 + 70)
        self.assertEqual(d.action, "revalidate")

    def test_window_applies_to_s_maxage_in_shared_cache(self):
        response = "max-age=1000, s-maxage=10, stale-while-revalidate=60"
        self.assertEqual(decide(response=response, shared=True, now=T0 + 30).action, "serve_stale")
        self.assertEqual(decide(response=response, shared=False, now=T0 + 30).action, "store_fresh")

    def test_window_with_zero_lifetime_still_serves_stale(self):
        d = decide(response="stale-while-revalidate=60", now=T0 + 5)
        self.assertEqual(d.action, "serve_stale")

    def test_malformed_swr_is_ignored(self):
        d = decide(response="max-age=10, stale-while-revalidate=-1", now=T0 + 30)
        self.assertEqual(d.action, "revalidate")

    def test_request_no_cache_prevents_serving_stale(self):
        d = decide(request="no-cache", response="max-age=10, stale-while-revalidate=60", now=T0 + 30)
        self.assertEqual(d.action, "revalidate")


class TestMalformedFreshnessIsStale(unittest.TestCase):
    def test_malformed_max_age_makes_response_stale(self):
        d = decide(response="max-age=-5", now=T0)
        self.assertEqual(d.action, "revalidate")
        self.assertIsNone(d.freshness_lifetime)
        self.assertEqual(d.reason, "malformed freshness directive")

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        d = decide(response="max-age=600, s-maxage=abc", shared=True, now=T0 + 1)
        self.assertEqual(d.action, "revalidate")
        self.assertIsNone(d.freshness_lifetime)

    def test_malformed_s_maxage_in_private_cache_uses_max_age(self):
        d = decide(response="max-age=600, s-maxage=abc", shared=False, now=T0 + 1)
        self.assertEqual(d.action, "store_fresh")

    def test_malformed_freshness_is_not_served_stale(self):
        d = decide(response="max-age=-1, stale-while-revalidate=600", now=T0 + 1)
        self.assertEqual(d.action, "revalidate")

    def test_missing_s_maxage_value_in_shared_cache_is_stale(self):
        d = decide(response="s-maxage, max-age=600", shared=True, now=T0)
        self.assertEqual(d.action, "revalidate")


if __name__ == "__main__":
    unittest.main()
