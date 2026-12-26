import unittest

from repo_ready.http_cache_validator_d26o7b_059 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseDirectives(unittest.TestCase):
    """C1: each directive is parsed, names case-insensitively."""

    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertFalse(cc.malformed)

    def test_s_maxage_parsed(self) -> None:
        cc = parse_cache_control("s-maxage=30")
        self.assertEqual(cc.s_maxage, 30)

    def test_no_cache_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=15")
        self.assertEqual(cc.stale_while_revalidate, 15)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("immutable").immutable)

    def test_private_parsed(self) -> None:
        cc = parse_cache_control("private")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_parsed(self) -> None:
        cc = parse_cache_control("public")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-Age=5, S-MAXAGE=6, No-Cache, NO-STORE, Stale-While-Revalidate=7, IMMUTABLE, Private, PUBLIC")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 6)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.stale_while_revalidate, 7)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_quoted_argument_honoured(self) -> None:
        cc = parse_cache_control('max-age="120"')
        self.assertEqual(cc.max_age, 120)

    def test_no_cache_with_field_list_is_no_cache(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=10')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 10)

    def test_empty_header(self) -> None:
        cc = parse_cache_control(None)
        self.assertEqual(cc.directives, {})
        self.assertEqual(parse_cache_control("  ").directives, {})


class TestFreshnessAndAge(unittest.TestCase):
    """C2: lifetime and current age."""

    def test_lifetime_from_max_age_private(self) -> None:
        cc = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_lifetime_from_max_age_shared(self) -> None:
        cc = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_lifetime_zero_without_freshness_info(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_current_age_adds_age_header_and_resident_time(self) -> None:
        self.assertEqual(current_age("10", 5.5), 15.5)

    def test_current_age_without_age_header(self) -> None:
        self.assertEqual(current_age(None, 3), 3)

    def test_current_age_never_negative_resident_time(self) -> None:
        self.assertEqual(current_age(None, -4), 0)


class TestActions(unittest.TestCase):
    """C2: deterministic actions for shared and private caches."""

    def test_store_fresh(self) -> None:
        d = decide_cache_action("max-age=60", resident_seconds=10, shared=True)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_revalidate_when_stale(self) -> None:
        d = decide_cache_action("max-age=60", resident_seconds=60, shared=False)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_serve_stale_within_swr(self) -> None:
        d = decide_cache_action("max-age=60, stale-while-revalidate=30", resident_seconds=80)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_bypass_for_private_response_in_shared_cache(self) -> None:
        d = decide_cache_action("private, max-age=60", shared=True)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_response_stored_by_private_cache(self) -> None:
        d = decide_cache_action("private, max-age=60", shared=False)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_shared_vs_private_differ_for_s_maxage(self) -> None:
        shared = decide_cache_action("s-maxage=10, max-age=100", resident_seconds=50, shared=True)
        private = decide_cache_action("s-maxage=10, max-age=100", resident_seconds=50, shared=False)
        self.assertEqual(shared.action, ACTION_REVALIDATE)
        self.assertEqual(private.action, ACTION_STORE_FRESH)

    def test_request_no_cache_forces_revalidation(self) -> None:
        d = decide_cache_action("max-age=60", request_cache_control="no-cache")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        d = decide_cache_action("max-age=60", request_cache_control="max-age=5", resident_seconds=10)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        d = decide_cache_action("no-cache, max-age=60", resident_seconds=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_must_revalidate_disables_swr(self) -> None:
        d = decide_cache_action("max-age=60, stale-while-revalidate=300, must-revalidate", resident_seconds=70)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_immutable_fresh_survives_request_no_cache(self) -> None:
        d = decide_cache_action("immutable, max-age=600", request_cache_control="no-cache", resident_seconds=1)
        self.assertEqual(d.action, ACTION_STORE_FRESH)


class TestMalformedAges(unittest.TestCase):
    """C3: malformed age directives are rejected without raising."""

    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_non_integer_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertIn("max-age", cc.malformed)

    def test_negative_age_header_is_treated_as_stale(self) -> None:
        self.assertEqual(parse_age_header("-3"), MAX_DELTA_SECONDS)

    def test_non_integer_age_header_does_not_raise(self) -> None:
        self.assertEqual(parse_age_header("ten"), MAX_DELTA_SECONDS)
        d = decide_cache_action("max-age=60", age_header="ten")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_absent_age_header_is_none(self) -> None:
        self.assertIsNone(parse_age_header(None))

    def test_value_above_2_31_is_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 999)), (2**31, False))
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)

    def test_quoted_digits_are_valid(self) -> None:
        self.assertEqual(parse_delta_seconds('"42"'), (42, False))


class TestS4(unittest.TestCase):
    """C4: s-maxage override, no-store precedence, stale-while-revalidate, malformed headers."""

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=500")
        self.assertEqual(freshness_lifetime(cc, shared=True), 500)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=500")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence_over_fresh(self) -> None:
        d = decide_cache_action("no-store, max-age=600", resident_seconds=0)
        self.assertEqual(d.action, ACTION_BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_precedence_over_fresh(self) -> None:
        d = decide_cache_action("max-age=600", request_cache_control="no-store", resident_seconds=0, shared=False)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_precedence_over_swr(self) -> None:
        d = decide_cache_action("no-store, max-age=10, stale-while-revalidate=100", resident_seconds=20)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_stale_while_revalidate_window_boundary(self) -> None:
        inside = decide_cache_action("max-age=60, stale-while-revalidate=30", resident_seconds=90)
        outside = decide_cache_action("max-age=60, stale-while-revalidate=30", resident_seconds=91)
        self.assertEqual(inside.action, ACTION_SERVE_STALE)
        self.assertEqual(outside.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-5")
        self.assertIn("s-maxage", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        d = decide_cache_action("max-age=600, s-maxage=-5", resident_seconds=1, shared=True)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)

    def test_empty_quoted_value_is_malformed(self) -> None:
        self.assertEqual(parse_delta_seconds('""'), (None, True))

    def test_conflicting_repeated_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_swr_is_ignored(self) -> None:
        d = decide_cache_action("max-age=60, stale-while-revalidate=x", resident_seconds=61)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_non_string_style_garbage_does_not_raise(self) -> None:
        for header in ['"', ",,,", "=", 'max-age="5', "max-age=\"5\\\"\""]:
            with self.subTest(header=header):
                decide_cache_action(header, request_cache_control=header, age_header=header)


if __name__ == "__main__":
    unittest.main()
