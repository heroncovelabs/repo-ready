import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d26o7b_186 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000.0  # response time / Date header base (epoch seconds)


def resp(cache_control: str | None, **extra: str) -> dict[str, str]:
    headers = dict(extra)
    if cache_control is not None:
        headers["Cache-Control"] = cache_control
    headers.setdefault("Date", formatdate(T0, usegmt=True))
    return headers


def decide(
    cache_control: str | None,
    *,
    shared: bool,
    age: float = 0.0,
    request: dict[str, str] | None = None,
    **extra: str,
):
    """Decide for a response received at T0 and inspected ``age`` seconds later."""
    return decide_cache_action(
        resp(cache_control, **extra),
        request,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + age,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_directives_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, Immutable, PRIVATE, Public, Must-Revalidate")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_field_list_arguments_count_as_the_directive(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_multiple_header_values_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_unknown_and_empty_directives_are_ignored(self) -> None:
        cc = parse_cache_control(" , x-custom=1,, max-age=5 ,")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_and_quoted_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds('"42"'), 42)

    def test_value_above_2_31_clamps_to_2_31(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), 2**31)
        self.assertEqual(parse_delta_seconds('"99999999999"'), 2**31)

    def test_missing_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(""))
        self.assertIsNone(parse_delta_seconds('""'))
        self.assertIsNone(parse_cache_control("max-age").max_age)
        self.assertIn("max-age", parse_cache_control("max-age").malformed)

    def test_negative_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds('"-1"'))
        self.assertIn("s-maxage", parse_cache_control("s-maxage=-1").malformed)

    def test_non_digit_values_are_malformed(self) -> None:
        for raw in ("1.5", "1e3", "abc", "12abc", "+5", " 5", "5 ", "0x10", "\u0665", '"5', '5"', "'5'"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(parse_cache_control("max-age=10, max-age=10").max_age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(resp("max-age=60, s-maxage=600"), shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime(resp("max-age=60, s-maxage=600"), shared=False), 60)
        self.assertEqual(freshness_lifetime(resp("s-maxage=600"), shared=False), 0)

    def test_expires_is_used_without_max_age(self) -> None:
        headers = resp(None, Expires=formatdate(T0 + 300, usegmt=True))
        self.assertEqual(freshness_lifetime(headers, shared=False), 300)

    def test_invalid_expires_is_stale(self) -> None:
        headers = resp(None, Expires="not a date")
        self.assertEqual(freshness_lifetime(headers, shared=False), 0)

    def test_missing_directives_give_zero(self) -> None:
        self.assertEqual(freshness_lifetime(resp(None), shared=False), 0)


class TestSMaxAgeOverride(unittest.TestCase):
    """C4: s-maxage overrides max-age in a shared cache only."""

    def test_shared_fresh_by_s_maxage_when_max_age_expired(self) -> None:
        d = decide("max-age=10, s-maxage=100", shared=True, age=50)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 100)

    def test_private_ignores_s_maxage_and_revalidates(self) -> None:
        d = decide("max-age=10, s-maxage=100", shared=False, age=50)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 10)

    def test_shared_s_maxage_zero_overrides_positive_max_age(self) -> None:
        d = decide("max-age=100, s-maxage=0", shared=True, age=1)
        self.assertEqual(d.action, ACTION_REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    """C4: no-store wins over every freshness directive."""

    def test_response_no_store_beats_fresh_s_maxage(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, s-maxage=100", shared=True).action, ACTION_BYPASS)

    def test_response_no_store_beats_public_and_immutable(self) -> None:
        self.assertEqual(decide("public, immutable, max-age=100, no-store", shared=False).action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh_response(self) -> None:
        d = decide("max-age=100", shared=False, request={"Cache-Control": "no-store"})
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=100, no-store", shared=False, age=50)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_shared_cache_bypasses_private_response(self) -> None:
        self.assertEqual(decide("private, max-age=100", shared=True).action, ACTION_BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False).action, ACTION_STORE_FRESH)


class TestStaleWhileRevalidate(unittest.TestCase):
    """C4: stale-while-revalidate allows serving stale inside its window."""

    def test_stale_inside_window_is_served_stale(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30", shared=False, age=35)
        self.assertEqual(d.action, ACTION_SERVE_STALE)

    def test_stale_at_window_edge_must_revalidate(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30", shared=False, age=40)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_stale_without_window_must_revalidate(self) -> None:
        self.assertEqual(decide("max-age=10", shared=False, age=11).action, ACTION_REVALIDATE)

    def test_no_cache_disables_stale_serving(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30, no-cache", shared=False, age=15)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=30, must-revalidate", shared=False, age=15)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_fresh_response_is_store_fresh_not_serve_stale(self) -> None:
        self.assertEqual(decide("max-age=10, stale-while-revalidate=30", shared=False, age=5).action, ACTION_STORE_FRESH)


class TestMalformedHeaders(unittest.TestCase):
    """C3: malformed age directives are rejected without crashing."""

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        for raw in ("s-maxage=-5", 's-maxage="abc"', "s-maxage", "s-maxage=1.5"):
            with self.subTest(raw=raw):
                headers = resp(f"max-age=100, {raw}")
                self.assertEqual(freshness_lifetime(headers, shared=True), 0)
                d = decide(f"max-age=100, {raw}", shared=True, age=1)
                self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_is_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime(resp("max-age=100, s-maxage=-5"), shared=False), 100)
        self.assertEqual(decide("max-age=100, s-maxage=-5", shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_malformed_max_age_is_stale(self) -> None:
        for raw in ("max-age=-1", "max-age=", "max-age", 'max-age="x"'):
            with self.subTest(raw=raw):
                self.assertEqual(freshness_lifetime(resp(raw), shared=False), 0)
                self.assertEqual(decide(raw, shared=False).action, ACTION_REVALIDATE)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        headers = resp("max-age=-1", Expires=formatdate(T0 + 300, usegmt=True))
        self.assertEqual(freshness_lifetime(headers, shared=False), 0)

    def test_oversized_max_age_is_clamped_not_malformed(self) -> None:
        cc = parse_cache_control("max-age=5000000000")
        self.assertEqual(cc.max_age, 2**31)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        d = decide("max-age=10, stale-while-revalidate=-3", shared=False, age=11)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_age_header_is_never_fresh(self) -> None:
        headers = resp("max-age=100", Age="-4")
        self.assertEqual(current_age(headers, request_time=T0, response_time=T0, now=T0), float("inf"))
        d = decide_cache_action(headers, None, shared=False, request_time=T0, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        d = decide("max-age=100", shared=False, request={"Cache-Control": "max-age=x"})
        self.assertEqual(d.action, ACTION_REVALIDATE)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_is_added(self) -> None:
        headers = resp("max-age=100", Age="30")
        self.assertEqual(current_age(headers, request_time=T0, response_time=T0, now=T0 + 5), 35)

    def test_request_response_delay_is_counted(self) -> None:
        headers = resp("max-age=100", Age="0")
        self.assertEqual(current_age(headers, request_time=T0 - 2, response_time=T0, now=T0), 2)

    def test_missing_date_uses_response_time(self) -> None:
        headers = {"Cache-Control": "max-age=100"}
        self.assertEqual(current_age(headers, request_time=T0, response_time=T0, now=T0 + 7), 7)


if __name__ == "__main__":
    unittest.main()
