"""Tests for repo_ready.http_cache_validator_d27o9b_023."""

from __future__ import annotations

import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d27o9b_023 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_000_000.0  # response time / Date header value (epoch seconds)


def _resp(cache_control: str | None = None, **extra: str) -> dict[str, str]:
    headers = {"Date": formatdate(T0, usegmt=True)}
    if cache_control is not None:
        headers["Cache-Control"] = cache_control
    headers.update(extra)
    return headers


def _decide(
    response: dict[str, str],
    *,
    shared: bool = True,
    age_seconds: float = 0,
    request: dict[str, str] | None = None,
):
    return decide(
        request or {},
        response,
        shared=shared,
        request_time=T0 + age_seconds,
        response_time=T0 + age_seconds,
        now=T0 + age_seconds,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, No-Cache, NO-STORE, Private, PUBLIC, Immutable, Must-Revalidate")
        self.assertEqual(cc.seconds("max-age"), 60)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)

    def test_s_maxage_and_stale_while_revalidate_are_parsed(self) -> None:
        cc = parse_cache_control("S-MaxAge=30, Stale-While-Revalidate=\"15\"")
        self.assertEqual(cc.seconds("s-maxage"), 30)
        self.assertEqual(cc.seconds("stale-while-revalidate"), 15)

    def test_no_cache_with_field_list_is_still_no_cache(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, Authorization", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.seconds("max-age"), 5)

    def test_absent_directives_report_absent(self) -> None:
        cc = parse_cache_control(None)
        self.assertIsNone(cc.seconds("max-age"))
        self.assertFalse(cc.has("s-maxage"))
        self.assertFalse(parse_cache_control("").no_store)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=abc, max-age=10, no-transform")
        self.assertEqual(cc.seconds("max-age"), 10)
        self.assertTrue(cc.has("no-transform"))

    def test_first_duplicate_age_directive_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").seconds("max-age"), 5)


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_and_quoted_digits_are_accepted(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("120"), 120)
        self.assertEqual(parse_delta_seconds('"42"'), 42)
        self.assertEqual(parse_delta_seconds(" 7 "), 7)

    def test_value_above_2_pow_31_is_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_malformed_values_raise_value_error(self) -> None:
        for bad in [None, "", "-1", "+5", "1.5", "abc", "10s", '"-3"', '""', "\u0664\u0662", "1e3"]:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    parse_delta_seconds(bad)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_expires_is_used_without_age_directives(self) -> None:
        cc = parse_cache_control(None)
        expires = formatdate(T0 + 300, usegmt=True)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=expires), 300)

    def test_invalid_expires_is_already_expired(self) -> None:
        cc = parse_cache_control(None)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires="0"), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires="garbage"), 0)


class TestSMaxAgeOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        response = _resp("max-age=600, s-maxage=60")
        self.assertEqual(_decide(response, shared=True, age_seconds=100).action, REVALIDATE)
        self.assertEqual(_decide(response, shared=True, age_seconds=100).freshness_lifetime, 60)

    def test_private_cache_keeps_max_age_and_ignores_s_maxage(self) -> None:
        response = _resp("max-age=600, s-maxage=60")
        decision = _decide(response, shared=False, age_seconds=100)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 600)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_wins_over_fresh_max_age(self) -> None:
        response = _resp("no-store, max-age=600")
        self.assertEqual(_decide(response, shared=True).action, BYPASS)
        self.assertEqual(_decide(response, shared=False).action, BYPASS)

    def test_request_no_store_wins_over_fresh_response(self) -> None:
        response = _resp("max-age=600")
        self.assertEqual(_decide(response, request={"Cache-Control": "no-store"}).action, BYPASS)

    def test_no_store_wins_over_stale_while_revalidate(self) -> None:
        response = _resp("no-store, max-age=10, stale-while-revalidate=100")
        self.assertEqual(_decide(response, age_seconds=50).action, BYPASS)

    def test_no_store_wins_over_s_maxage_in_shared_cache(self) -> None:
        response = _resp("no-store, s-maxage=600")
        self.assertEqual(_decide(response, shared=True).action, BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_within_window_is_served_stale(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=30")
        decision = _decide(response, age_seconds=80)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual(decision.current_age, 80)

    def test_stale_at_window_edge_is_still_served_stale(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=30")
        self.assertEqual(_decide(response, age_seconds=90).action, SERVE_STALE)

    def test_stale_past_window_must_revalidate(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=30")
        self.assertEqual(_decide(response, age_seconds=91).action, REVALIDATE)

    def test_stale_without_window_must_revalidate(self) -> None:
        response = _resp("max-age=60")
        self.assertEqual(_decide(response, age_seconds=61).action, REVALIDATE)

    def test_must_revalidate_disables_serving_stale(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=300, must-revalidate")
        self.assertEqual(_decide(response, age_seconds=70).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=-5")
        self.assertEqual(_decide(response, age_seconds=70).action, REVALIDATE)

    def test_fresh_response_inside_lifetime_is_stored_fresh(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=30")
        self.assertEqual(_decide(response, age_seconds=59).action, STORE_FRESH)


class TestSharedVsPrivate(unittest.TestCase):
    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = _resp("private, max-age=60")
        self.assertEqual(_decide(response, shared=True).action, BYPASS)
        self.assertEqual(_decide(response, shared=False).action, STORE_FRESH)

    def test_public_response_is_stored_by_shared_cache(self) -> None:
        response = _resp("public, max-age=60")
        self.assertEqual(_decide(response, shared=True).action, STORE_FRESH)

    def test_request_no_cache_forces_revalidation(self) -> None:
        response = _resp("max-age=60")
        self.assertEqual(_decide(response, request={"Cache-Control": "No-Cache"}).action, REVALIDATE)

    def test_response_no_cache_forces_revalidation(self) -> None:
        response = _resp("no-cache, max-age=60")
        self.assertEqual(_decide(response).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        response = _resp("max-age=600")
        request = {"Cache-Control": "max-age=10"}
        self.assertEqual(_decide(response, age_seconds=5, request=request).action, STORE_FRESH)
        self.assertEqual(_decide(response, age_seconds=11, request=request).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        response = _resp("max-age=60, stale-while-revalidate=30")
        first = _decide(response, age_seconds=75)
        second = _decide(response, age_seconds=75)
        self.assertEqual(first, second)


class TestCurrentAge(unittest.TestCase):
    def test_age_grows_with_resident_time(self) -> None:
        self.assertEqual(current_age(now=T0 + 25, response_time=T0, date=T0), 25)

    def test_age_header_counts_towards_age(self) -> None:
        self.assertEqual(current_age(now=T0 + 10, response_time=T0, date=T0, age_header="30"), 40)

    def test_missing_date_falls_back_to_response_time(self) -> None:
        self.assertEqual(current_age(now=T0 + 5, response_time=T0), 5)

    def test_age_header_above_limit_is_clamped(self) -> None:
        age = current_age(now=T0, response_time=T0, date=T0, age_header=str(2**40))
        self.assertEqual(age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_stale_not_crash(self) -> None:
        response = _resp("max-age=-10")
        decision = _decide(response)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_non_integer_max_age_is_stale(self) -> None:
        response = _resp("max-age=1.5")
        self.assertEqual(_decide(response).action, REVALIDATE)

    def test_missing_max_age_value_is_stale(self) -> None:
        response = _resp("max-age")
        self.assertEqual(_decide(response).freshness_lifetime, 0)
        self.assertEqual(_decide(_resp("max-age=")).freshness_lifetime, 0)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        response = _resp("max-age=abc", Expires=formatdate(T0 + 500, usegmt=True))
        self.assertEqual(_decide(response).freshness_lifetime, 0)

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back_to_max_age(self) -> None:
        response = _resp("s-maxage=-1, max-age=600")
        decision = _decide(response, shared=True, age_seconds=1)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_with_stale_while_revalidate_can_serve_stale(self) -> None:
        response = _resp("s-maxage=bogus, max-age=600, stale-while-revalidate=60")
        self.assertEqual(_decide(response, shared=True, age_seconds=10).action, SERVE_STALE)

    def test_quoted_malformed_value_is_stale(self) -> None:
        response = _resp('max-age="-3"')
        self.assertEqual(_decide(response).freshness_lifetime, 0)

    def test_malformed_request_max_age_treated_as_zero(self) -> None:
        response = _resp("max-age=600")
        decision = _decide(response, age_seconds=2, request={"Cache-Control": "max-age=-1"})
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_treated_as_stale(self) -> None:
        response = _resp("max-age=600", Age="-4")
        decision = _decide(response, age_seconds=1)
        self.assertEqual(decision.current_age, MAX_DELTA_SECONDS)
        self.assertEqual(decision.action, REVALIDATE)

    def test_non_ascii_digit_age_header_is_treated_as_stale(self) -> None:
        response = _resp("max-age=600", Age="\u0661\u0662")
        self.assertEqual(_decide(response).action, REVALIDATE)

    def test_garbage_cache_control_never_raises(self) -> None:
        for header in [",,,", "=", "=5", 'max-age="unterminated', "no-store=", "  ", "max-age=5=6"]:
            with self.subTest(header=header):
                decision = _decide(_resp(header))
                self.assertIn(decision.action, {STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS})

    def test_invalid_date_header_does_not_crash(self) -> None:
        response = _resp("max-age=60", Date="not a date")
        decision = decide({}, response, shared=True, request_time=T0, response_time=T0, now=T0 + 1)
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
