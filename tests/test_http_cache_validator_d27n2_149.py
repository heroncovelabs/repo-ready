import unittest

from repo_ready.http_cache_validator_d27n2_149 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_request_cache_control,
    parse_response_cache_control,
)


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_parsed(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=120").s_maxage, 120)

    def test_no_cache_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("immutable").immutable)

    def test_private_parsed(self) -> None:
        self.assertTrue(parse_cache_control("private").private)

    def test_public_parsed(self) -> None:
        self.assertTrue(parse_cache_control("public").public)

    def test_must_revalidate_and_proxy_revalidate_parsed(self) -> None:
        cc = parse_cache_control("must-revalidate, proxy-revalidate")
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=6, No-Cache, NO-STORE, Stale-While-Revalidate=7, IMMUTABLE, Private, PUBLIC")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 6)
        self.assertEqual(cc.stale_while_revalidate, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_delta_seconds_accepted(self) -> None:
        cc = parse_cache_control('max-age="60"')
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_multiple_header_values_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_request_and_response_parsers_agree(self) -> None:
        value = "max-age=3, no-cache"
        self.assertEqual(parse_request_cache_control(value), parse_cache_control(value))
        self.assertEqual(parse_response_cache_control(value), parse_cache_control(value))

    def test_absent_header_gives_empty_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("community=\"UCI\", max-age=4")
        self.assertEqual(cc.max_age, 4)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_comma_does_not_split_directive(self) -> None:
        cc = parse_cache_control('no-cache="a,max-age=9", max-age=4')
        self.assertEqual(cc.max_age, 4)
        self.assertTrue(cc.no_cache)


class TestFreshnessAndAge(unittest.TestCase):
    def test_shared_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_private_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_private_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_current_age_includes_resident_time(self) -> None:
        age = current_age(request_time=100, response_time=100, now=130, date_value=100)
        self.assertEqual(age, 30)

    def test_current_age_uses_age_header_when_larger(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, age_value=50, date_value=100)
        self.assertEqual(age, 50)

    def test_current_age_uses_apparent_age_when_larger(self) -> None:
        # Date says the response was generated 40s before it arrived.
        age = current_age(request_time=100, response_time=100, now=100, age_value=5, date_value=60)
        self.assertEqual(age, 40)

    def test_current_age_without_date_header(self) -> None:
        age = current_age(request_time=0, response_time=5, now=10, age_value=2)
        self.assertEqual(age, 7 + 5)

    def test_age_header_parsing(self) -> None:
        self.assertIsNone(parse_age_header(None))
        self.assertEqual(parse_age_header("12"), 12)
        self.assertEqual(parse_age_header("99999999999"), MAX_DELTA_SECONDS)


class TestDecisions(unittest.TestCase):
    def test_fresh_response_is_store_fresh(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertIs(decide_cache_action(cc, 10, shared=True), CacheAction.STORE_FRESH)

    def test_stale_response_revalidates(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertIs(decide_cache_action(cc, 60, shared=False), CacheAction.REVALIDATE)

    def test_zero_lifetime_is_never_fresh(self) -> None:
        self.assertIs(decide_cache_action(CacheControl(), 0, shared=False), CacheAction.REVALIDATE)

    def test_no_store_bypasses(self) -> None:
        cc = parse_cache_control("max-age=60, no-store")
        self.assertIs(decide_cache_action(cc, 0, shared=False), CacheAction.BYPASS)

    def test_shared_private_bypasses_but_private_cache_stores(self) -> None:
        cc = parse_cache_control("max-age=60, private")
        self.assertIs(decide_cache_action(cc, 0, shared=True), CacheAction.BYPASS)
        self.assertIs(decide_cache_action(cc, 0, shared=False), CacheAction.STORE_FRESH)

    def test_shared_uses_s_maxage_for_action(self) -> None:
        cc = parse_cache_control("max-age=5, s-maxage=50")
        self.assertIs(decide_cache_action(cc, 30, shared=True), CacheAction.STORE_FRESH)
        self.assertIs(decide_cache_action(cc, 30, shared=False), CacheAction.REVALIDATE)

    def test_request_no_store_bypasses(self) -> None:
        resp = parse_cache_control("max-age=60")
        req = parse_request_cache_control("no-store")
        self.assertIs(decide_cache_action(resp, 0, shared=False, request=req), CacheAction.BYPASS)

    def test_request_no_cache_revalidates_fresh_response(self) -> None:
        resp = parse_cache_control("max-age=60")
        req = parse_request_cache_control("no-cache")
        self.assertIs(decide_cache_action(resp, 0, shared=False, request=req), CacheAction.REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        resp = parse_cache_control("max-age=60")
        req = parse_request_cache_control("max-age=5")
        self.assertIs(decide_cache_action(resp, 10, shared=False, request=req), CacheAction.REVALIDATE)

    def test_must_revalidate_stale_does_not_serve_stale(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=100, must-revalidate")
        self.assertIs(decide_cache_action(cc, 15, shared=False), CacheAction.REVALIDATE)

    def test_proxy_revalidate_only_applies_to_shared(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=100, proxy-revalidate")
        self.assertIs(decide_cache_action(cc, 15, shared=True), CacheAction.REVALIDATE)
        self.assertIs(decide_cache_action(cc, 15, shared=False), CacheAction.SERVE_STALE)

    def test_response_no_cache_revalidates_fresh_response(self) -> None:
        cc = parse_cache_control("max-age=60, no-cache")
        self.assertIs(decide_cache_action(cc, 0, shared=False), CacheAction.REVALIDATE)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_serve_stale_inside_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertIs(decide_cache_action(cc, 25, shared=False), CacheAction.SERVE_STALE)

    def test_revalidate_after_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertIs(decide_cache_action(cc, 40, shared=False), CacheAction.REVALIDATE)

    def test_window_boundary_is_exclusive(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertIs(decide_cache_action(cc, 40, shared=False), CacheAction.REVALIDATE)
        self.assertIs(decide_cache_action(cc, 39.5, shared=False), CacheAction.SERVE_STALE)

    def test_window_measured_from_shared_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=1000, s-maxage=10, stale-while-revalidate=5")
        self.assertIs(decide_cache_action(cc, 12, shared=True), CacheAction.SERVE_STALE)
        self.assertIs(decide_cache_action(cc, 16, shared=True), CacheAction.REVALIDATE)


class TestSMaxAgeOverride(unittest.TestCase):
    def test_shared_s_maxage_overrides_max_age(self) -> None:
        cc = parse_cache_control("max-age=0, s-maxage=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_s_maxage_zero_overrides_positive_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertIs(decide_cache_action(cc, 1, shared=True), CacheAction.REVALIDATE)

    def test_malformed_s_maxage_uses_max_age_in_private(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertIs(decide_cache_action(cc, 1, shared=False), CacheAction.STORE_FRESH)


class TestNoStorePrecedence(unittest.TestCase):
    def test_no_store_beats_fresh_lifetime(self) -> None:
        cc = parse_cache_control("max-age=3600, no-store")
        self.assertIs(decide_cache_action(cc, 0, shared=False), CacheAction.BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=100, no-store")
        self.assertIs(decide_cache_action(cc, 20, shared=False), CacheAction.BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        cc = parse_cache_control("no-cache, no-store")
        self.assertIs(decide_cache_action(cc, 0, shared=True), CacheAction.BYPASS)

    def test_no_store_on_request_beats_fresh_response(self) -> None:
        resp = parse_cache_control("max-age=3600")
        req = parse_request_cache_control("no-store")
        self.assertIs(decide_cache_action(resp, 0, shared=False, request=req), CacheAction.BYPASS)


class TestMalformedHeaders(unittest.TestCase):
    def assertMalformed(self, value: str, name: str) -> CacheControl:
        cc = parse_cache_control(value)
        self.assertIn(name, cc.malformed)
        return cc

    def test_negative_max_age_is_malformed(self) -> None:
        cc = self.assertMalformed("max-age=-5", "max-age")
        self.assertIsNone(cc.max_age)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_non_digit_max_age_is_malformed(self) -> None:
        self.assertMalformed("max-age=10s", "max-age")

    def test_plus_sign_is_malformed(self) -> None:
        self.assertMalformed("max-age=+5", "max-age")

    def test_decimal_max_age_is_malformed(self) -> None:
        self.assertMalformed("max-age=1.5", "max-age")

    def test_empty_value_is_malformed(self) -> None:
        self.assertMalformed("max-age=", "max-age")
        self.assertMalformed('max-age=""', "max-age")

    def test_missing_value_is_malformed(self) -> None:
        self.assertMalformed("max-age", "max-age")

    def test_quoted_non_digits_is_malformed(self) -> None:
        self.assertMalformed('max-age="5 s"', "max-age")

    def test_negative_s_maxage_is_malformed(self) -> None:
        self.assertMalformed("s-maxage=-1", "s-maxage")

    def test_non_digit_stale_while_revalidate_is_malformed(self) -> None:
        cc = self.assertMalformed("stale-while-revalidate=x", "stale-while-revalidate")
        self.assertIsNone(cc.stale_while_revalidate)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=-3")
        self.assertIs(decide_cache_action(cc, 11, shared=False), CacheAction.REVALIDATE)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        self.assertMalformed("max-age=5, max-age=6", "max-age")

    def test_equal_duplicate_max_age_is_not_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_overflow_clamped_to_two_to_the_31(self) -> None:
        cc = parse_cache_control("max-age=99999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)
        self.assertEqual(freshness_lifetime(cc, shared=False), 2**31)

    def test_huge_digit_string_does_not_crash(self) -> None:
        cc = parse_cache_control("max-age=" + "9" * 5000)
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_overflow_at_boundary(self) -> None:
        self.assertEqual(parse_cache_control("max-age=2147483648").max_age, 2**31)
        self.assertEqual(parse_cache_control("max-age=2147483647").max_age, 2**31 - 1)

    def test_non_string_items_do_not_crash(self) -> None:
        cc = parse_cache_control([None, "max-age=3"])  # type: ignore[list-item]
        self.assertEqual(cc.max_age, 3)

    def test_malformed_age_header_is_treated_as_very_old(self) -> None:
        self.assertEqual(parse_age_header("-1"), MAX_DELTA_SECONDS)
        self.assertEqual(parse_age_header("abc"), MAX_DELTA_SECONDS)

    def test_malformed_directive_never_raises_on_garbage(self) -> None:
        for value in ["", ",,,", "=", '"', 'max-age="', "max-age=\\", "\x00=\xff"]:
            with self.subTest(value=value):
                parse_cache_control(value)
                decide_cache_action(parse_cache_control(value), 0, shared=True)


if __name__ == "__main__":
    unittest.main()
