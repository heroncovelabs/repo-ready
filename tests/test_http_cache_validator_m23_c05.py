import unittest

from repo_ready.http_cache_validator_m23_c05 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide_action,
    parse_age,
    parse_cache_control,
)

NONE = CacheControl()


def _decide(req=NONE, resp=NONE, *, shared=True, age=0.0, lifetime=None):
    if lifetime is None:
        lifetime = compute_freshness_lifetime(resp, shared)
    return decide_action(
        req, resp, shared=shared, current_age=age, freshness_lifetime=lifetime
    )


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty_yield_defaults(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , "), CacheControl())

    def test_all_known_directives(self):
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, must-revalidate, immutable, private, public"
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

    def test_case_insensitive_names_and_whitespace(self):
        cc = parse_cache_control("  MAX-AGE = 5 ,S-MaxAge=7, No-Cache, IMMUTABLE ")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.immutable)

    def test_quoted_delta_seconds_are_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_quoted_field_list_with_comma_does_not_split(self):
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age=10')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=3, extension")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_cache_control(60)


class TestMalformedAge(unittest.TestCase):
    def test_negative_max_age_is_rejected_not_crashing(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_non_integer_values_are_rejected(self):
        for bad in ("max-age=abc", "max-age=1.5", "max-age=", "max-age", "max-age=1e3",
                    "s-maxage=-5", "stale-while-revalidate=x", "max-age=+5",
                    "max-age=\u0661\u0662"):
            with self.subTest(header=bad):
                cc = parse_cache_control(bad)
                self.assertIsNone(cc.max_age if "max-age" in bad else cc.s_maxage
                                  if "s-maxage" in bad else cc.stale_while_revalidate)
                self.assertTrue(cc.malformed)

    def test_malformed_does_not_clear_other_directives(self):
        cc = parse_cache_control("max-age=abc, no-store")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.no_store)

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_identical_duplicates_are_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_malformed_then_valid_stays_rejected(self):
        cc = parse_cache_control("max-age=-1, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_age(self):
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertEqual(parse_age('"7"'), 7)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("2.0"))
        self.assertIsNone(parse_age("nan"))
        self.assertIsNone(parse_age(""))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self):
        resp = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(compute_freshness_lifetime(resp, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self):
        resp = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(compute_freshness_lifetime(resp, shared=False), 60)

    def test_no_lifetime_is_none(self):
        self.assertIsNone(compute_freshness_lifetime(NONE, shared=True))

    def test_s_maxage_alone_for_private_cache_is_none(self):
        resp = parse_cache_control("s-maxage=10")
        self.assertIsNone(compute_freshness_lifetime(resp, shared=False))
        self.assertEqual(compute_freshness_lifetime(resp, shared=True), 10)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self):
        self.assertEqual(compute_current_age(None, None, 100.0, 130.0), 30.0)

    def test_age_header_counts(self):
        self.assertEqual(compute_current_age(20, None, 100.0, 105.0), 25.0)

    def test_apparent_age_from_date_wins_when_larger(self):
        # Date is 50s before response_time -> apparent age 50 > Age header 20.
        self.assertEqual(compute_current_age(20, 50.0, 100.0, 100.0), 50.0)

    def test_clock_skew_is_clamped(self):
        # Date in the future and Age negative: nothing negative leaks out.
        self.assertEqual(compute_current_age(-5, 200.0, 100.0, 100.0), 0.0)

    def test_negative_now_interval_clamped(self):
        self.assertEqual(compute_current_age(None, None, 100.0, 90.0), 0.0)


class TestDecideAction(unittest.TestCase):
    def test_fresh_is_store_fresh(self):
        resp = parse_cache_control("max-age=60")
        self.assertEqual(_decide(resp=resp, age=10), ACTION_STORE_FRESH)

    def test_stale_without_swr_revalidates(self):
        resp = parse_cache_control("max-age=60")
        self.assertEqual(_decide(resp=resp, age=60), ACTION_REVALIDATE)

    def test_no_freshness_info_revalidates(self):
        self.assertEqual(_decide(resp=NONE, age=0), ACTION_REVALIDATE)

    def test_s_maxage_override_shared_vs_private(self):
        resp = parse_cache_control("max-age=10, s-maxage=100")
        # age 50: fresh for shared (s-maxage 100), stale for private (max-age 10).
        self.assertEqual(_decide(resp=resp, age=50, shared=True), ACTION_STORE_FRESH)
        self.assertEqual(_decide(resp=resp, age=50, shared=False), ACTION_REVALIDATE)

    def test_no_store_precedence_over_fresh_and_s_maxage(self):
        resp = parse_cache_control("max-age=100, s-maxage=100, no-store")
        self.assertEqual(_decide(resp=resp, age=1, shared=True), ACTION_BYPASS)
        self.assertEqual(_decide(resp=resp, age=1, shared=False), ACTION_BYPASS)

    def test_request_no_store_bypasses(self):
        req = parse_cache_control("no-store")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(_decide(req=req, resp=resp, age=1), ACTION_BYPASS)

    def test_no_store_beats_no_cache_and_swr(self):
        resp = parse_cache_control("max-age=1, stale-while-revalidate=99, no-store, no-cache")
        self.assertEqual(_decide(resp=resp, age=5), ACTION_BYPASS)

    def test_private_response_bypasses_shared_only(self):
        resp = parse_cache_control("max-age=100, private")
        self.assertEqual(_decide(resp=resp, age=1, shared=True), ACTION_BYPASS)
        self.assertEqual(_decide(resp=resp, age=1, shared=False), ACTION_STORE_FRESH)

    def test_no_cache_forces_revalidate_even_when_fresh(self):
        resp = parse_cache_control("max-age=100, no-cache")
        self.assertEqual(_decide(resp=resp, age=1), ACTION_REVALIDATE)

    def test_request_no_cache_forces_revalidate(self):
        req = parse_cache_control("no-cache")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(_decide(req=req, resp=resp, age=1), ACTION_REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(_decide(resp=resp, age=60), ACTION_SERVE_STALE)
        self.assertEqual(_decide(resp=resp, age=90), ACTION_SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(_decide(resp=resp, age=90.5), ACTION_REVALIDATE)

    def test_must_revalidate_disables_swr(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(_decide(resp=resp, age=70), ACTION_REVALIDATE)

    def test_request_max_age_limits_freshness(self):
        req = parse_cache_control("max-age=5")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(_decide(req=req, resp=resp, age=4), ACTION_STORE_FRESH)
        self.assertEqual(_decide(req=req, resp=resp, age=5), ACTION_REVALIDATE)

    def test_request_max_age_without_response_lifetime_revalidates(self):
        req = parse_cache_control("max-age=5")
        self.assertEqual(_decide(req=req, resp=NONE, age=0), ACTION_REVALIDATE)

    def test_malformed_response_max_age_gives_no_lifetime(self):
        resp = parse_cache_control("max-age=-1")
        self.assertEqual(_decide(resp=resp, age=0), ACTION_REVALIDATE)

    def test_immutable_fresh_is_store_fresh(self):
        resp = parse_cache_control("max-age=31536000, immutable")
        self.assertEqual(_decide(resp=resp, age=10), ACTION_STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
