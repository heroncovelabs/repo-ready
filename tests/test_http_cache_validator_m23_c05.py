import unittest

from repo_ready.http_cache_validator_m23_c05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class ParseCacheControlTests(unittest.TestCase):
    def test_none_and_empty_give_defaults(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_parsed(self):
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, no-cache, "
            "no-store, must-revalidate, private, public, immutable"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.malformed, ())

    def test_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, NO-Store, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)

    def test_no_cache_and_private_with_field_names_are_flags(self):
        cc = parse_cache_control('no-cache="Set-Cookie", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_unknown_directives_are_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=5, x-custom")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_zero_max_age_is_kept(self):
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_malformed_negative_is_rejected(self):
        cc = parse_cache_control("max-age=-1, s-maxage=-5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_malformed_non_integer_is_rejected(self):
        cc = parse_cache_control("max-age=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "stale-while-revalidate"))

    def test_missing_or_empty_value_is_rejected(self):
        cc = parse_cache_control("max-age, s-maxage=, max-age=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "max-age"))

    def test_plus_sign_and_whitespace_inside_number_rejected(self):
        cc = parse_cache_control("max-age=+5, s-maxage=1 2")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)

    def test_conflicting_duplicates_are_ignored(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicates_are_accepted(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_very_large_value_does_not_crash(self):
        cc = parse_cache_control("max-age=" + "9" * 50)
        self.assertEqual(cc.max_age, int("9" * 50))


class ParseAgeTests(unittest.TestCase):
    def test_valid_age(self):
        self.assertEqual(parse_age("42"), 42)
        self.assertEqual(parse_age(" 0 "), 0)

    def test_invalid_age_returns_none(self):
        for value in (None, "", "-1", "1.5", "abc", "1e3", "+3"):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))


class FreshnessAndAgeTests(unittest.TestCase):
    def test_shared_cache_prefers_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self):
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_resident_time(self):
        self.assertEqual(
            current_age(now=1100, response_time=1000, date=1000), 100
        )

    def test_current_age_uses_age_header_when_larger(self):
        self.assertEqual(
            current_age(now=1010, response_time=1000, date=1000, age=50), 60
        )

    def test_current_age_clamps_clock_skew(self):
        self.assertEqual(
            current_age(now=900, response_time=1000, date=1100, age=None), 0
        )

    def test_current_age_without_date_or_age(self):
        self.assertEqual(current_age(now=1005, response_time=1000), 5)


class DecideActionTests(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self):
        cc = parse_cache_control("max-age=60")
        d = decide_action(cc, age=10)
        self.assertEqual(d.action, STORE_FRESH)

    def test_stale_response_revalidates(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide_action(cc, age=60).action, REVALIDATE)

    def test_zero_lifetime_always_revalidates(self):
        self.assertEqual(
            decide_action(CacheControl(), age=0).action, REVALIDATE
        )

    def test_s_maxage_override_on_shared_cache(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide_action(cc, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_action(cc, age=50, shared=False).action, REVALIDATE)

    def test_no_store_precedence_over_fresh(self):
        cc = parse_cache_control("max-age=100, no-store")
        d = decide_action(cc, age=0)
        self.assertEqual((d.action, d.reason), (BYPASS, "no-store"))

    def test_request_no_store_precedence(self):
        resp = parse_cache_control("max-age=100")
        req = parse_cache_control("no-store")
        d = decide_action(resp, age=0, request=req, shared=False)
        self.assertEqual(d.action, BYPASS)

    def test_no_store_beats_no_cache(self):
        cc = parse_cache_control("no-cache, no-store")
        self.assertEqual(decide_action(cc, age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self):
        cc = parse_cache_control("max-age=100, private")
        self.assertEqual(decide_action(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide_action(cc, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation_even_when_fresh(self):
        cc = parse_cache_control("max-age=100, no-cache")
        self.assertEqual(decide_action(cc, age=0).action, REVALIDATE)

    def test_request_no_cache_forces_revalidation(self):
        resp = parse_cache_control("max-age=100")
        req = parse_cache_control("no-cache")
        self.assertEqual(
            decide_action(resp, age=0, request=req).action, REVALIDATE
        )

    def test_request_max_age_limits_freshness(self):
        resp = parse_cache_control("max-age=100")
        req = parse_cache_control("max-age=5")
        self.assertEqual(decide_action(resp, age=3, request=req).action, STORE_FRESH)
        self.assertEqual(decide_action(resp, age=6, request=req).action, REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_action(cc, age=60).action, SERVE_STALE)
        self.assertEqual(decide_action(cc, age=90).action, SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        d = decide_action(cc, age=91)
        self.assertEqual((d.action, d.reason), (REVALIDATE, "stale"))

    def test_stale_while_revalidate_zero_window(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=0")
        self.assertEqual(decide_action(cc, age=60).action, SERVE_STALE)
        self.assertEqual(decide_action(cc, age=61).action, REVALIDATE)

    def test_must_revalidate_disables_stale_while_revalidate(self):
        cc = parse_cache_control(
            "max-age=60, stale-while-revalidate=30, must-revalidate"
        )
        self.assertEqual(decide_action(cc, age=61).action, REVALIDATE)

    def test_malformed_swr_is_ignored(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=-1")
        self.assertEqual(decide_action(cc, age=61).action, REVALIDATE)

    def test_malformed_max_age_is_treated_as_no_lifetime(self):
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(decide_action(cc, age=0).action, REVALIDATE)

    def test_negative_age_raises_value_error(self):
        with self.assertRaises(ValueError):
            decide_action(CacheControl(), age=-1)

    def test_decision_is_deterministic(self):
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        results = {decide_action(cc, age=75) for _ in range(5)}
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
