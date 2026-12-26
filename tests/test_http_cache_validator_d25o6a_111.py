import unittest

from repo_ready.http_cache_validator_d25o6a_111 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    evaluate_response,
    parse_age_header,
    parse_cache_control,
    parse_http_date,
)

T0 = 1_700_000_000.0  # request and response time
DATE_HDR = "Tue, 14 Nov 2023 22:13:20 GMT"  # == T0 exactly


def headers(cache_control: str | None = None, **extra: str) -> dict[str, str]:
    h: dict[str, str] = {"Date": DATE_HDR}
    if cache_control is not None:
        h["Cache-Control"] = cache_control
    h.update(extra)
    return h


def decide(
    cache_control: str | None,
    *,
    shared: bool,
    elapsed: float = 0.0,
    request_cache_control: str | None = None,
    **extra: str,
):
    request_headers = None
    if request_cache_control is not None:
        request_headers = {"Cache-Control": request_cache_control}
    return evaluate_response(
        headers(cache_control, **extra),
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        request_headers=request_headers,
    )


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertFalse(cc.max_age_malformed)

    def test_s_maxage_parsed(self) -> None:
        cc = parse_cache_control("s-maxage=30")
        self.assertEqual(cc.s_maxage, 30)
        self.assertFalse(cc.s_maxage_malformed)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=15")
        self.assertEqual(cc.stale_while_revalidate, 15)
        self.assertFalse(cc.stale_while_revalidate_malformed)

    def test_no_cache_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, immutable").immutable)

    def test_private_and_public_parsed(self) -> None:
        self.assertTrue(parse_cache_control("private").private)
        self.assertFalse(parse_cache_control("private").public)
        self.assertTrue(parse_cache_control("public").public)
        self.assertFalse(parse_cache_control("public").private)

    def test_must_revalidate_parsed(self) -> None:
        self.assertTrue(parse_cache_control("must-revalidate").must_revalidate)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Cache, NO-STORE, Private, IMMUTABLE")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)

    def test_stale_while_revalidate_name_case_insensitive(self) -> None:
        self.assertEqual(
            parse_cache_control("Stale-While-Revalidate=9").stale_while_revalidate, 9
        )

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_whitespace_around_tokens_tolerated(self) -> None:
        self.assertEqual(parse_cache_control("  max-age = 10 ,  no-cache  ").max_age, 10)

    def test_unknown_directives_recorded(self) -> None:
        cc = parse_cache_control("max-age=1, x-custom, Foo=bar")
        self.assertEqual(cc.unknown, ("x-custom", "foo"))

    def test_none_and_empty_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_field_list_does_not_split_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.unknown, ())

    def test_large_value_clamped_to_2_pow_31(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)

    def test_value_exactly_2_pow_31_kept(self) -> None:
        self.assertEqual(parse_cache_control("max-age=2147483648").max_age, 2**31)

    def test_value_just_below_clamp_kept(self) -> None:
        self.assertEqual(parse_cache_control("max-age=2147483647").max_age, 2**31 - 1)

    def test_huge_digit_string_does_not_crash(self) -> None:
        cc = parse_cache_control("max-age=" + "9" * 5000)
        self.assertEqual(cc.max_age, 2**31)

    def test_leading_zeros_accepted(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0007").max_age, 7)


class TestMalformedHeaders(unittest.TestCase):
    """C3: malformed negative or non-integer ages are rejected without crashing."""

    def assertMalformed(self, value: str, field: str) -> None:
        cc = parse_cache_control(value)
        self.assertIsNone(getattr(cc, field), value)
        self.assertTrue(getattr(cc, field + "_malformed"), value)

    def test_negative_max_age_is_malformed(self) -> None:
        self.assertMalformed("max-age=-1", "max_age")

    def test_negative_s_maxage_is_malformed(self) -> None:
        self.assertMalformed("s-maxage=-5", "s_maxage")

    def test_negative_stale_while_revalidate_is_malformed(self) -> None:
        self.assertMalformed("stale-while-revalidate=-2", "stale_while_revalidate")

    def test_quoted_negative_is_malformed(self) -> None:
        self.assertMalformed('max-age="-1"', "max_age")

    def test_non_integer_max_age_is_malformed(self) -> None:
        self.assertMalformed("max-age=1.5", "max_age")

    def test_plus_sign_is_malformed(self) -> None:
        self.assertMalformed("max-age=+5", "max_age")

    def test_hex_and_exponent_are_malformed(self) -> None:
        self.assertMalformed("max-age=0x10", "max_age")
        self.assertMalformed("max-age=1e3", "max_age")

    def test_empty_value_is_malformed(self) -> None:
        self.assertMalformed("max-age=", "max_age")
        self.assertMalformed('max-age=""', "max_age")

    def test_bare_max_age_is_malformed(self) -> None:
        self.assertMalformed("max-age", "max_age")

    def test_words_are_malformed(self) -> None:
        self.assertMalformed("max-age=forever", "max_age")

    def test_conflicting_duplicates_are_malformed(self) -> None:
        self.assertMalformed("max-age=5, max-age=10", "max_age")

    def test_identical_duplicates_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)

    def test_malformed_never_raises_on_odd_input(self) -> None:
        for value in ['max-age="', 'max-age=""""', "max-age=\\", "=, ,=5", "\"", "max-age=1\x00"]:
            parse_cache_control(value)  # must not raise

    def test_non_string_input_is_safe(self) -> None:
        self.assertEqual(parse_cache_control(12345), CacheControl())  # type: ignore[arg-type]

    def test_malformed_age_header_is_rejected(self) -> None:
        self.assertIsNone(parse_age_header("-3"))
        self.assertIsNone(parse_age_header("abc"))
        self.assertIsNone(parse_age_header(None))
        self.assertEqual(parse_age_header('"42"'), 42)
        self.assertEqual(parse_age_header("9" * 50), 2**31)

    def test_malformed_age_header_forces_revalidation(self) -> None:
        decision = evaluate_response(
            {"Date": DATE_HDR, "Cache-Control": "max-age=600", "Age": "-1"},
            shared=True,
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIsNone(decision.current_age)

    def test_malformed_expires_gives_zero_lifetime(self) -> None:
        decision = evaluate_response(
            {"Date": DATE_HDR, "Expires": "not a date"},
            shared=False,
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=600", shared=False, request_cache_control="max-age=-1")
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.reason, "malformed request max-age")

    def test_malformed_max_age_is_stale_not_fresh(self) -> None:
        decision = decide("max-age=-1", shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)


class TestSMaxageOverride(unittest.TestCase):
    """C4: s-maxage overrides max-age in shared caches only."""

    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 30)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 600)

    def test_s_maxage_can_extend_lifetime_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=900")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 900)

    def test_shared_cache_expires_after_s_maxage_not_max_age(self) -> None:
        resp = {"Date": DATE_HDR, "Cache-Control": "max-age=600, s-maxage=30"}
        at_25 = evaluate_response(resp, shared=True, request_time=T0, response_time=T0, now=T0 + 25)
        at_31 = evaluate_response(resp, shared=True, request_time=T0, response_time=T0, now=T0 + 31)
        self.assertEqual(at_25.action, STORE_FRESH)
        self.assertEqual(at_31.action, REVALIDATE)
        self.assertEqual(at_31.freshness_lifetime, 30)

    def test_private_cache_still_fresh_past_s_maxage(self) -> None:
        resp = {"Date": DATE_HDR, "Cache-Control": "max-age=600, s-maxage=30"}
        decision = evaluate_response(resp, shared=False, request_time=T0, response_time=T0, now=T0 + 31)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_in_shared_cache_is_stale(self) -> None:
        decision = decide("max-age=600, s-maxage=abc", shared=True)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_in_private_cache_is_ignored(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 600)

    def test_s_maxage_only_in_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=50")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 50)
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 0)

    def test_s_maxage_zero_is_stale_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=0")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)


class TestNoStorePrecedence(unittest.TestCase):
    """C4: no-store wins over every other directive."""

    def test_response_no_store_bypasses_even_when_fresh(self) -> None:
        decision = decide("no-store, max-age=600", shared=False)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "no-store")

    def test_response_no_store_beats_stale_while_revalidate(self) -> None:
        decision = decide("no-store, max-age=1, stale-while-revalidate=600", shared=False, elapsed=5)
        self.assertEqual(decision.action, BYPASS)

    def test_response_no_store_bypasses_private_cache(self) -> None:
        self.assertEqual(decide("no-store", shared=False).action, BYPASS)

    def test_response_no_store_bypasses_shared_cache(self) -> None:
        self.assertEqual(decide("no-store, s-maxage=600", shared=True).action, BYPASS)

    def test_request_no_store_bypasses_fresh_response(self) -> None:
        decision = decide("max-age=600", shared=False, request_cache_control="no-store")
        self.assertEqual(decision.action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(decide("no-store, no-cache", shared=False).action, BYPASS)

    def test_no_store_beats_malformed_directives(self) -> None:
        self.assertEqual(decide("no-store, max-age=-1", shared=True).action, BYPASS)

    def test_no_store_beats_age_unknown(self) -> None:
        decision = evaluate_response(
            {"Date": DATE_HDR, "Cache-Control": "no-store", "Age": "bad"},
            shared=False,
            request_time=T0,
            response_time=T0,
            now=T0,
        )
        self.assertEqual(decision.action, BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    """C4: stale-while-revalidate allows serving stale within its window."""

    def test_within_window_serves_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=30", shared=False, elapsed=20)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual(decision.reason, "stale-while-revalidate")

    def test_window_boundary_is_exclusive(self) -> None:
        # overshoot == 30 means the window [0, 30) has closed.
        decision = decide("max-age=10, stale-while-revalidate=30", shared=False, elapsed=40)
        self.assertEqual(decision.action, REVALIDATE)

    def test_just_inside_window_serves_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=30", shared=False, elapsed=39)
        self.assertEqual(decision.action, SERVE_STALE)

    def test_past_window_revalidates(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=30", shared=False, elapsed=500)
        self.assertEqual(decision.action, REVALIDATE)

    def test_still_fresh_stores_fresh_not_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=30", shared=False, elapsed=5)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_without_directive_stale_revalidates(self) -> None:
        decision = decide("max-age=10", shared=False, elapsed=11)
        self.assertEqual(decision.action, REVALIDATE)

    def test_must_revalidate_disables_serve_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=30, must-revalidate", shared=False, elapsed=20)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_cache_disables_serve_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=30, no-cache", shared=False, elapsed=20)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_swr_is_not_honoured(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-30", shared=False, elapsed=20)
        self.assertEqual(decision.action, REVALIDATE)

    def test_swr_uses_shared_lifetime_from_s_maxage(self) -> None:
        decision = decide("max-age=600, s-maxage=10, stale-while-revalidate=30", shared=True, elapsed=20)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual(decision.freshness_lifetime, 10)

    def test_private_response_in_shared_cache_is_bypassed_not_served_stale(self) -> None:
        decision = decide("private, max-age=10, stale-while-revalidate=30", shared=True, elapsed=20)
        self.assertEqual(decision.action, BYPASS)


class TestDecisionsAndAge(unittest.TestCase):
    """C2: lifetime, age and deterministic actions for shared and private caches."""

    def test_actions_vocabulary(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_fresh_response_store_fresh(self) -> None:
        decision = decide("max-age=60", shared=False, elapsed=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.current_age, 10)
        self.assertEqual(decision.freshness_lifetime, 60)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("max-age=60", shared=False, elapsed=60).action, REVALIDATE)

    def test_private_response_bypassed_in_shared_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)

    def test_private_response_stored_in_private_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_no_cache_response_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide("max-age=60", shared=False, request_cache_control="No-Cache")
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        decision = decide("max-age=60", shared=False, elapsed=20, request_cache_control="max-age=10")
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.reason, "request max-age exceeded")

    def test_request_max_age_satisfied_stores_fresh(self) -> None:
        decision = decide("max-age=60", shared=False, elapsed=5, request_cache_control="max-age=10")
        self.assertEqual(decision.action, STORE_FRESH)

    def test_no_directives_is_stale(self) -> None:
        decision = evaluate_response(
            {"Date": DATE_HDR}, shared=False, request_time=T0, response_time=T0, now=T0
        )
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_expires_minus_date_used_without_max_age(self) -> None:
        resp = {"Date": DATE_HDR, "Expires": "Tue, 14 Nov 2023 22:14:20 GMT"}
        decision = evaluate_response(resp, shared=False, request_time=T0, response_time=T0, now=T0 + 30)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_max_age_overrides_expires(self) -> None:
        resp = {"Date": DATE_HDR, "Cache-Control": "max-age=5", "Expires": "Tue, 14 Nov 2023 22:14:20 GMT"}
        decision = evaluate_response(resp, shared=False, request_time=T0, response_time=T0, now=T0 + 30)
        self.assertEqual(decision.action, REVALIDATE)

    def test_huge_max_age_clamped_lifetime(self) -> None:
        decision = decide("max-age=99999999999", shared=False)
        self.assertEqual(decision.freshness_lifetime, 2**31)

    def test_age_header_counts_toward_current_age(self) -> None:
        resp = {"Date": DATE_HDR, "Cache-Control": "max-age=60", "Age": "50"}
        decision = evaluate_response(resp, shared=False, request_time=T0, response_time=T0, now=T0)
        self.assertEqual(decision.current_age, 50)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = evaluate_response(resp, shared=False, request_time=T0, response_time=T0, now=T0 + 10)
        self.assertEqual(stale.action, REVALIDATE)

    def test_header_names_case_insensitive(self) -> None:
        resp = {"date": DATE_HDR, "CACHE-CONTROL": "max-age=60"}
        decision = evaluate_response(resp, shared=False, request_time=T0, response_time=T0, now=T0 + 1)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_request_cache_control_header_name_case_insensitive(self) -> None:
        decision = evaluate_response(
            {"Date": DATE_HDR, "Cache-Control": "max-age=60"},
            shared=False,
            request_time=T0,
            response_time=T0,
            now=T0,
            request_headers={"cache-control": "no-cache"},
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_decide_is_deterministic(self) -> None:
        first = decide("max-age=10, stale-while-revalidate=30", shared=True, elapsed=20)
        second = decide("max-age=10, stale-while-revalidate=30", shared=True, elapsed=20)
        self.assertEqual(first, second)

    def test_current_age_rfc_formula(self) -> None:
        # Response generated 100s before it arrived (Date is 100s old, delay 2s),
        # Age says 10s, and it has been resident 5s.
        age = compute_current_age(
            request_time=1000.0,
            response_time=1002.0,
            now=1007.0,
            date=900,
            age_value=10,
        )
        # apparent_age = 1002-900 = 102; corrected_age_value = 10+2 = 12;
        # initial = max(102, 12) = 102; resident = 5 -> 107.
        self.assertEqual(age, 107.0)

    def test_current_age_without_date_uses_response_time(self) -> None:
        age = compute_current_age(request_time=T0, response_time=T0, now=T0 + 3, date=None)
        self.assertEqual(age, 3.0)

    def test_decide_cache_action_direct(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(
            decide_cache_action(cc, shared=False, freshness_lifetime=10, current_age=9).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide_cache_action(cc, shared=False, freshness_lifetime=10, current_age=None).action,
            REVALIDATE,
        )

    def test_parse_http_date_rejects_garbage(self) -> None:
        self.assertIsNone(parse_http_date("nope"))
        self.assertIsNone(parse_http_date(None))
        self.assertIsNone(parse_http_date(""))
        self.assertEqual(parse_http_date(DATE_HDR), 1_700_000_000)


if __name__ == "__main__":
    unittest.main()
