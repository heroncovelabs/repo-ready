import unittest

from repo_ready.http_cache_validator_d25o4_099 import (
    BYPASS,
    DELTA_SECONDS_MAX,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NONE = CacheControl()


class TestParsing(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MAXAGE=20, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=5, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)

    def test_private_and_public_parsed(self) -> None:
        cc = parse_cache_control("Private")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)
        cc = parse_cache_control("public")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_quoted_string_with_comma_does_not_split(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, Age", max-age=7')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 7)

    def test_multiple_header_lines_combined(self) -> None:
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_none_and_empty_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), NONE)
        self.assertEqual(parse_cache_control(""), NONE)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, must-revalidate, max-age=1")
        self.assertEqual(cc.max_age, 1)
        self.assertEqual(cc.malformed, frozenset())


class TestMalformed(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_non_integer_max_age_is_malformed(self) -> None:
        for value in ("1.5", "abc", "+3", "10s", '""', "1e3", " "):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.is_malformed("max-age"))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertIsNone(cc.max_age)

    def test_malformed_does_not_crash_on_huge_digits(self) -> None:
        cc = parse_cache_control("max-age=" + "9" * 5000)
        self.assertEqual(cc.max_age, DELTA_SECONDS_MAX)

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_identical_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertFalse(cc.is_malformed("max-age"))

    def test_malformed_stale_while_revalidate_has_no_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=-5")
        self.assertTrue(cc.is_malformed("stale-while-revalidate"))
        d = decide(NONE, cc, shared=False, current_age=12)
        self.assertEqual(d.action, REVALIDATE)

    def test_parse_delta_seconds_helper(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds('"42"'), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-0"))
        self.assertIsNone(parse_delta_seconds("1_000"))


class TestClamping(unittest.TestCase):
    def test_value_above_2_31_counts_as_2_31(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)

    def test_value_at_2_31_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_value_below_limit_unchanged(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 - 1)), 2**31 - 1)


class TestSMaxAgeOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self) -> None:
        cc = parse_cache_control("max-age=300, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        d = decide(NONE, cc, shared=True, current_age=1)
        self.assertEqual(d.action, REVALIDATE)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=300, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 300)
        d = decide(NONE, cc, shared=False, current_age=1)
        self.assertEqual(d.action, STORE_FRESH)

    def test_s_maxage_alone_only_counts_for_shared(self) -> None:
        cc = parse_cache_control("s-maxage=50")
        self.assertEqual(freshness_lifetime(cc, shared=True), 50)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_max_age(self) -> None:
        cc = parse_cache_control("max-age=600, no-store")
        self.assertEqual(decide(NONE, cc, shared=False, current_age=0).action, BYPASS)

    def test_request_no_store_beats_fresh_response(self) -> None:
        req = parse_cache_control("no-store")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(decide(req, resp, shared=True, current_age=0).action, BYPASS)

    def test_no_store_beats_s_maxage_in_shared(self) -> None:
        cc = parse_cache_control("s-maxage=600, no-store")
        self.assertEqual(decide(NONE, cc, shared=True, current_age=0).action, BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=1, stale-while-revalidate=60, no-store")
        self.assertEqual(decide(NONE, cc, shared=False, current_age=5).action, BYPASS)

    def test_shared_private_response_bypassed(self) -> None:
        cc = parse_cache_control("private, max-age=600")
        self.assertEqual(decide(NONE, cc, shared=True, current_age=0).action, BYPASS)
        self.assertEqual(decide(NONE, cc, shared=False, current_age=0).action, STORE_FRESH)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_serves_stale(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        d = decide(NONE, cc, shared=False, current_age=25)
        self.assertEqual(d.action, SERVE_STALE)
        self.assertEqual(d.freshness_lifetime, 10)
        self.assertEqual(d.current_age, 25)

    def test_stale_at_window_edge_serves_stale(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(NONE, cc, shared=False, current_age=40).action, SERVE_STALE)

    def test_stale_past_window_revalidates(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(NONE, cc, shared=False, current_age=41).action, REVALIDATE)

    def test_fresh_entry_ignores_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(NONE, cc, shared=False, current_age=9).action, STORE_FRESH)

    def test_no_cache_beats_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30, no-cache")
        self.assertEqual(decide(NONE, cc, shared=False, current_age=15).action, REVALIDATE)

    def test_window_uses_s_maxage_lifetime_in_shared(self) -> None:
        cc = parse_cache_control("max-age=1000, s-maxage=10, stale-while-revalidate=5")
        self.assertEqual(decide(NONE, cc, shared=True, current_age=14).action, SERVE_STALE)
        self.assertEqual(decide(NONE, cc, shared=True, current_age=16).action, REVALIDATE)


class TestDecisions(unittest.TestCase):
    def test_actions_are_all_reachable(self) -> None:
        seen = {
            decide(NONE, parse_cache_control("no-store"), shared=False, current_age=0).action,
            decide(NONE, parse_cache_control("max-age=5"), shared=False, current_age=0).action,
            decide(NONE, parse_cache_control("max-age=5, stale-while-revalidate=5"),
                   shared=False, current_age=6).action,
            decide(NONE, parse_cache_control("max-age=5"), shared=False, current_age=6).action,
        }
        self.assertEqual(seen, {BYPASS, STORE_FRESH, SERVE_STALE, REVALIDATE})

    def test_request_no_cache_revalidates_fresh_entry(self) -> None:
        req = parse_cache_control("no-cache")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(decide(req, resp, shared=True, current_age=0).action, REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        req = parse_cache_control("max-age=5")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(decide(req, resp, shared=False, current_age=4).action, STORE_FRESH)
        self.assertEqual(decide(req, resp, shared=False, current_age=5).action, REVALIDATE)

    def test_malformed_request_max_age_revalidates(self) -> None:
        req = parse_cache_control("max-age=-2")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(decide(req, resp, shared=False, current_age=0).action, REVALIDATE)

    def test_no_directives_revalidates(self) -> None:
        self.assertEqual(decide(NONE, NONE, shared=True, current_age=0).action, REVALIDATE)

    def test_shared_and_private_differ_on_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=5, s-maxage=600")
        self.assertEqual(decide(NONE, cc, shared=True, current_age=100).action, STORE_FRESH)
        self.assertEqual(decide(NONE, cc, shared=False, current_age=100).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=10")
        first = decide(NONE, cc, shared=False, current_age=15)
        for _ in range(3):
            self.assertEqual(decide(NONE, cc, shared=False, current_age=15), first)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_adds_to_age(self) -> None:
        self.assertEqual(current_age(now=130, response_time=100), 30)

    def test_age_header_counts(self) -> None:
        self.assertEqual(
            current_age(now=100, response_time=100, age_header="20"), 20
        )

    def test_malformed_age_header_ignored(self) -> None:
        for value in ("-5", "soon", "1.5"):
            with self.subTest(value=value):
                self.assertEqual(
                    current_age(now=100, response_time=100, age_header=value), 0
                )

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(
            current_age(now=100, response_time=100, date=90), 10
        )

    def test_negative_clamped_to_zero(self) -> None:
        self.assertEqual(current_age(now=50, response_time=100, date=200), 0)


if __name__ == "__main__":
    unittest.main()
