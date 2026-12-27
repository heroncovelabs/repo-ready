import unittest

from repo_ready.http_cache_validator_d27o10c_036 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
    parse_http_date,
)

T0 = 1_700_000_000.0
DATE_HDR = "Tue, 14 Nov 2023 22:13:20 GMT"  # epoch 1_700_000_000


def ev(res: dict, req: dict | None = None, *, shared: bool = True, elapsed: float = 0.0) -> object:
    """Evaluate a response received at T0 and checked at T0 + elapsed."""
    return evaluate(
        request_headers=req or {},
        response_headers={"Date": DATE_HDR, **res},
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertIn("max-age", cc.present)

    def test_s_maxage_parsed(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=30").s_maxage, 30)

    def test_no_cache_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_cache_with_field_list_is_true(self) -> None:
        self.assertTrue(parse_cache_control('no-cache="Set-Cookie, X-Foo"').no_cache)

    def test_no_store_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        self.assertEqual(parse_cache_control("stale-while-revalidate=5").stale_while_revalidate, 5)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_private_parsed(self) -> None:
        cc = parse_cache_control("private")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_parsed(self) -> None:
        cc = parse_cache_control("public")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, No-Store, S-MaxAge=20, Private")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_quoted_delta_value_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_multiple_field_lines_combined(self) -> None:
        cc = parse_cache_control(["public", "max-age=7"])
        self.assertTrue(cc.public)
        self.assertEqual(cc.max_age, 7)

    def test_none_and_empty_input(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_unknown_directive_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_delta_value_clamped_to_2_pow_31(self) -> None:
        cc = parse_cache_control(f"max-age={2**40}")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)

    def test_delta_exactly_2_pow_31_kept(self) -> None:
        self.assertEqual(parse_delta_seconds("2147483648"), 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_missing_max_age_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_empty_max_age_value_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)

    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self) -> None:
        for raw in ("1.5", "abc", "+5", "5s", "0x10", '"-3"', '""'):
            with self.subTest(raw=raw):
                self.assertIn("max-age", parse_cache_control(f"max-age={raw}").malformed)

    def test_unicode_digits_are_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=\u0661\u0662").malformed)

    def test_malformed_s_maxage_is_recorded(self) -> None:
        self.assertIn("s-maxage", parse_cache_control("s-maxage=-5").malformed)

    def test_malformed_stale_while_revalidate_is_recorded(self) -> None:
        self.assertIn("stale-while-revalidate", parse_cache_control("stale-while-revalidate=x").malformed)

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertNotIn("max-age", cc.malformed)

    def test_garbage_input_does_not_raise(self) -> None:
        for raw in (",,,", "=", "=5", '"unterminated', "max-age=\"5", "\x00\xff", ", ,max-age=1,"):
            with self.subTest(raw=raw):
                parse_cache_control(raw)

    def test_malformed_age_header_is_not_fresh(self) -> None:
        res = ev({"Cache-Control": "max-age=600", "Age": "-10"})
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_non_numeric_age_header_does_not_raise(self) -> None:
        res = ev({"Cache-Control": "max-age=600", "Age": "soon"})
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-1"), shared=False), 0)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        res = ev({"Cache-Control": "max-age=600"}, {"Cache-Control": "max-age=-1"}, elapsed=1)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_invalid_expires_is_expired(self) -> None:
        res = ev({"Cache-Control": "", "Expires": "not a date"})
        self.assertEqual(res.freshness_lifetime, 0)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_invalid_http_date_returns_none(self) -> None:
        self.assertIsNone(parse_http_date("yesterday"))
        self.assertIsNone(parse_http_date(None))
        self.assertIsNone(parse_http_date("   "))

    def test_parse_delta_seconds_rejects_missing(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_shared_is_stale_end_to_end(self) -> None:
        res = ev({"Cache-Control": "max-age=100, s-maxage=abc"})
        self.assertEqual(res.freshness_lifetime, 0)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_max_age_used_when_s_maxage_absent_in_shared(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=100"), shared=True), 100)

    def test_expires_minus_date_used_without_max_age(self) -> None:
        cc = parse_cache_control("")
        lifetime = freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 50)
        self.assertEqual(lifetime, 50)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 50), 5)

    def test_expires_without_date_uses_response_time(self) -> None:
        res = evaluate(
            request_headers={},
            response_headers={"Expires": "Tue, 14 Nov 2023 22:14:20 GMT"},
            shared=True,
            request_time=T0,
            response_time=T0,
            now=T0 + 1,
        )
        self.assertEqual(res.freshness_lifetime, 60)
        self.assertEqual(res.action, ACTION_STORE_FRESH)


class TestCurrentAge(unittest.TestCase):
    def test_age_from_resident_time_only(self) -> None:
        self.assertEqual(
            current_age(age_value=None, date=T0, request_time=T0, response_time=T0, now=T0 + 7),
            7.0,
        )

    def test_age_header_counts(self) -> None:
        self.assertEqual(
            current_age(age_value=30, date=T0, request_time=T0, response_time=T0, now=T0 + 5),
            35.0,
        )

    def test_apparent_age_wins_when_date_is_old(self) -> None:
        self.assertEqual(
            current_age(age_value=0, date=T0 - 100, request_time=T0, response_time=T0, now=T0),
            100.0,
        )

    def test_missing_date_uses_response_time(self) -> None:
        # apparent age 0, response delay 2, resident time 1
        self.assertEqual(
            current_age(age_value=None, date=None, request_time=T0, response_time=T0 + 2, now=T0 + 3),
            3.0,
        )


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_lifetime(self) -> None:
        res = ev({"Cache-Control": "max-age=600, no-store"})
        self.assertEqual(res.action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_response(self) -> None:
        res = ev({"Cache-Control": "max-age=600"}, {"Cache-Control": "no-store"})
        self.assertEqual(res.action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        res = ev({"Cache-Control": "max-age=1, stale-while-revalidate=600, no-store"}, elapsed=5)
        self.assertEqual(res.action, ACTION_BYPASS)

    def test_no_store_beats_s_maxage_in_shared_cache(self) -> None:
        res = ev({"Cache-Control": "s-maxage=600, no-store"})
        self.assertEqual(res.action, ACTION_BYPASS)

    def test_private_response_bypassed_by_shared_cache(self) -> None:
        self.assertEqual(ev({"Cache-Control": "max-age=600, private"}).action, ACTION_BYPASS)

    def test_private_response_fresh_in_private_cache(self) -> None:
        res = ev({"Cache-Control": "max-age=600, private"}, shared=False)
        self.assertEqual(res.action, ACTION_STORE_FRESH)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_within_window_serves_stale(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=30"}, elapsed=20)
        self.assertEqual(res.action, ACTION_SERVE_STALE)

    def test_at_window_edge_serves_stale(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=30"}, elapsed=40)
        self.assertEqual(res.action, ACTION_SERVE_STALE)

    def test_past_window_revalidates(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=30"}, elapsed=41)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_zero_window_never_serves_stale(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=0"}, elapsed=11)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_no_cache_beats_stale_while_revalidate(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=30, no-cache"}, elapsed=11)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_malformed_swr_gives_no_window(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=-3"}, elapsed=11)
        self.assertEqual(res.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_not_used_when_fresh(self) -> None:
        res = ev({"Cache-Control": "max-age=10, stale-while-revalidate=30"}, elapsed=5)
        self.assertEqual(res.action, ACTION_STORE_FRESH)


class TestDecideActions(unittest.TestCase):
    def test_fresh_stores(self) -> None:
        d = decide(CacheControl(), CacheControl(max_age=10), shared=True, freshness=10, age=9.5)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        d = decide(CacheControl(), CacheControl(), shared=True, freshness=10, age=10)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        d = decide(CacheControl(max_age=5), CacheControl(), shared=True, freshness=100, age=6)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        d = decide(CacheControl(no_cache=True), CacheControl(), shared=True, freshness=100, age=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_bypass_action_for_no_store(self) -> None:
        d = decide(CacheControl(), CacheControl(no_store=True), shared=False, freshness=100, age=1)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_decision_is_deterministic(self) -> None:
        args = dict(shared=True, freshness=10, age=12.0)
        res = CacheControl(stale_while_revalidate=5)
        self.assertEqual(decide(CacheControl(), res, **args), decide(CacheControl(), res, **args))


if __name__ == "__main__":
    unittest.main()
