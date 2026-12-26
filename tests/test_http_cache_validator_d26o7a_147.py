import unittest

from repo_ready.http_cache_validator_d26o7a_147 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

EMPTY = CacheControl()


class TestParse(unittest.TestCase):
    def test_empty_and_none_headers_are_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), EMPTY)
        self.assertEqual(parse_cache_control(""), EMPTY)
        self.assertEqual(parse_cache_control("   "), EMPTY)

    def test_max_age_is_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertFalse(cc.is_malformed("max-age"))

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-Age=30, S-MAXAGE=40, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.s_maxage, 40)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_each_named_directive_is_parsed(self) -> None:
        cc = parse_cache_control(
            "max-age=1, s-maxage=2, stale-while-revalidate=3, no-cache, "
            "no-store, must-revalidate, immutable, private, public"
        )
        self.assertEqual(cc.max_age, 1)
        self.assertEqual(cc.s_maxage, 2)
        self.assertEqual(cc.stale_while_revalidate, 3)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_immutable_is_parsed_alone(self) -> None:
        cc = parse_cache_control("Immutable, max-age=31536000")
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.max_age, 31536000)

    def test_private_and_public_are_parsed(self) -> None:
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertFalse(parse_cache_control("PRIVATE").public)
        self.assertTrue(parse_cache_control("public").public)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_quoted_string_may_contain_comma(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=10')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5, weird")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_delta_above_2_pow_31_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)

    def test_delta_exactly_2_pow_31_is_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_max_age_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_max_age_empty_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_non_integer_max_age_is_malformed(self) -> None:
        for raw in ("1.5", "abc", "10s", "+10", "0x1F", '"abc"', '"5', "\u0661\u0662"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.is_malformed("max-age"))

    def test_malformed_s_maxage_is_recorded(self) -> None:
        cc = parse_cache_control("s-maxage=-1")
        self.assertIsNone(cc.s_maxage)
        self.assertTrue(cc.is_malformed("s-maxage"))

    def test_malformed_stale_while_revalidate_is_recorded(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=x")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.is_malformed("stale-while-revalidate"))

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_identical_duplicate_max_age_is_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertFalse(cc.is_malformed("max-age"))

    def test_malformed_header_never_raises(self) -> None:
        for raw in (",,,", '"', '"unterminated', "=", "max-age==3", "\\", ",max-age=1,"):
            with self.subTest(raw=raw):
                parse_cache_control(raw)


class TestAge(unittest.TestCase):
    def test_missing_age_is_zero_plus_resident(self) -> None:
        self.assertEqual(current_age(None, 7), 7)

    def test_age_header_adds_to_resident_time(self) -> None:
        self.assertEqual(current_age("100", 25), 125)

    def test_malformed_age_header_is_treated_as_stale(self) -> None:
        self.assertEqual(current_age("-3", 0), MAX_DELTA_SECONDS)
        self.assertEqual(current_age("soon", 0), MAX_DELTA_SECONDS)

    def test_negative_resident_time_is_ignored(self) -> None:
        self.assertEqual(current_age("10", -50), 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_yields_stale_decision_in_shared_cache(self) -> None:
        resp = parse_cache_control("max-age=60, s-maxage=oops")
        action = decide_action(EMPTY, resp, current_age=1, shared=True)
        self.assertEqual(action, ACTION_REVALIDATE)

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_freshness_directive_gives_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)
        self.assertEqual(freshness_lifetime(EMPTY, shared=False), 0)

    def test_s_maxage_zero_is_respected(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestDecideAction(unittest.TestCase):
    def test_fresh_response_is_store_fresh(self) -> None:
        resp = parse_cache_control("max-age=60")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=59, shared=False), ACTION_STORE_FRESH
        )

    def test_response_at_lifetime_is_not_fresh(self) -> None:
        resp = parse_cache_control("max-age=60")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=60, shared=False), ACTION_REVALIDATE
        )

    def test_shared_cache_uses_s_maxage_for_decision(self) -> None:
        resp = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=50, shared=True), ACTION_STORE_FRESH
        )
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=50, shared=False), ACTION_REVALIDATE
        )

    def test_no_store_on_response_takes_precedence_over_fresh(self) -> None:
        resp = parse_cache_control("max-age=600, no-store")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(
                    decide_action(EMPTY, resp, current_age=0, shared=shared),
                    ACTION_BYPASS,
                )

    def test_no_store_on_request_takes_precedence_over_fresh(self) -> None:
        req = parse_cache_control("no-store")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(
            decide_action(req, resp, current_age=0, shared=False), ACTION_BYPASS
        )

    def test_no_store_takes_precedence_over_stale_while_revalidate(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=100, no-store")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=20, shared=False), ACTION_BYPASS
        )

    def test_no_store_takes_precedence_over_no_cache(self) -> None:
        resp = parse_cache_control("no-cache, no-store")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=0, shared=True), ACTION_BYPASS
        )

    def test_shared_cache_bypasses_private_response(self) -> None:
        resp = parse_cache_control("private, max-age=60")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=0, shared=True), ACTION_BYPASS
        )
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=0, shared=False), ACTION_STORE_FRESH
        )

    def test_stale_within_stale_while_revalidate_is_serve_stale(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=25, shared=False), ACTION_SERVE_STALE
        )

    def test_stale_beyond_stale_while_revalidate_revalidates(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=40, shared=False), ACTION_REVALIDATE
        )

    def test_stale_while_revalidate_window_is_exclusive(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=40, shared=False), ACTION_REVALIDATE
        )
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=39, shared=False), ACTION_SERVE_STALE
        )

    def test_stale_while_revalidate_measured_from_s_maxage_in_shared(self) -> None:
        resp = parse_cache_control("max-age=1000, s-maxage=10, stale-while-revalidate=30")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=25, shared=True), ACTION_SERVE_STALE
        )

    def test_must_revalidate_disables_serve_stale(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=15, shared=False), ACTION_REVALIDATE
        )

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=-4")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=11, shared=False), ACTION_REVALIDATE
        )

    def test_response_no_cache_forces_revalidate_even_when_fresh(self) -> None:
        resp = parse_cache_control("max-age=600, no-cache")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=0, shared=False), ACTION_REVALIDATE
        )

    def test_request_no_cache_forces_revalidate_even_when_fresh(self) -> None:
        req = parse_cache_control("no-cache")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(
            decide_action(req, resp, current_age=0, shared=False), ACTION_REVALIDATE
        )

    def test_request_no_cache_forces_revalidate_even_within_swr(self) -> None:
        req = parse_cache_control("no-cache")
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(
            decide_action(req, resp, current_age=15, shared=False), ACTION_REVALIDATE
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        req = parse_cache_control("max-age=5")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(
            decide_action(req, resp, current_age=5, shared=False), ACTION_STORE_FRESH
        )
        self.assertEqual(
            decide_action(req, resp, current_age=6, shared=False), ACTION_REVALIDATE
        )

    def test_malformed_request_max_age_revalidates(self) -> None:
        req = parse_cache_control("max-age=abc")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(
            decide_action(req, resp, current_age=0, shared=False), ACTION_REVALIDATE
        )

    def test_malformed_response_max_age_revalidates(self) -> None:
        resp = parse_cache_control("max-age=-1")
        self.assertEqual(
            decide_action(EMPTY, resp, current_age=0, shared=False), ACTION_REVALIDATE
        )

    def test_missing_freshness_info_revalidates(self) -> None:
        self.assertEqual(
            decide_action(EMPTY, EMPTY, current_age=0, shared=True), ACTION_REVALIDATE
        )

    def test_decision_is_deterministic(self) -> None:
        req = parse_cache_control("max-age=20")
        resp = parse_cache_control("max-age=10, stale-while-revalidate=5")
        results = {
            decide_action(req, resp, current_age=12, shared=False) for _ in range(5)
        }
        self.assertEqual(results, {ACTION_SERVE_STALE})


class TestDeltaSeconds(unittest.TestCase):
    def test_digits_only(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("007"), 7)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(""))
        self.assertIsNone(parse_delta_seconds("-0"))


if __name__ == "__main__":
    unittest.main()
