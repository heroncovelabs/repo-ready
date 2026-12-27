from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d27o10c_209 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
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


# --- parsing -----------------------------------------------------------------


def test_parse_basic_response_directives() -> None:
    cc = parse_cache_control("max-age=60, s-maxage=120, stale-while-revalidate=30, immutable, public")
    assert cc.max_age == 60
    assert cc.s_maxage == 120
    assert cc.stale_while_revalidate == 30
    assert cc.immutable is True
    assert cc.public is True
    assert cc.private is False
    assert cc.no_cache is False
    assert cc.no_store is False
    assert cc.invalid == ()


def test_parse_is_case_insensitive() -> None:
    cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Cache, NO-STORE, Private, IMMUTABLE")
    assert cc.max_age == 5
    assert cc.s_maxage == 7
    assert cc.no_cache and cc.no_store and cc.private and cc.immutable


def test_parse_quoted_argument_and_private_field_list() -> None:
    cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Token", no-cache="Age"')
    assert cc.max_age == 30
    assert cc.private is True
    assert cc.no_cache is True
    assert cc.invalid == ()


@pytest.mark.parametrize("header", [None, "", "   ", ",,,", 123])
def test_parse_empty_or_non_string_yields_defaults(header) -> None:
    assert parse_cache_control(header) == CacheControl()


def test_parse_whitespace_and_empty_items_tolerated() -> None:
    cc = parse_cache_control("  max-age = 10 ,, no-store ,  ")
    assert cc.max_age == 10
    assert cc.no_store is True


def test_parse_clamps_huge_delta() -> None:
    cc = parse_cache_control(f"max-age={'9' * 30}")
    assert cc.max_age == MAX_DELTA_SECONDS


# --- malformed headers -------------------------------------------------------


@pytest.mark.parametrize("value", ["-1", "abc", "1.5", "", "1e3", "+5", "0x10", "10s"])
def test_malformed_delta_is_ignored_and_reported(value: str) -> None:
    cc = parse_cache_control(f"max-age={value}")
    assert cc.max_age is None
    assert cc.invalid == ("max-age",)


def test_malformed_s_maxage_and_swr_reported_without_crash() -> None:
    cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, max-age=3")
    assert cc.s_maxage is None
    assert cc.stale_while_revalidate is None
    assert cc.max_age == 3
    assert set(cc.invalid) == {"s-maxage", "stale-while-revalidate"}


def test_missing_argument_for_delta_directive_is_invalid() -> None:
    cc = parse_cache_control("max-age")
    assert cc.max_age is None
    assert cc.invalid == ("max-age",)


def test_conflicting_duplicates_are_invalid() -> None:
    cc = parse_cache_control("max-age=10, max-age=20")
    assert cc.max_age is None
    assert cc.invalid == ("max-age",)


def test_identical_duplicates_are_accepted() -> None:
    cc = parse_cache_control("max-age=10, max-age=10")
    assert cc.max_age == 10
    assert cc.invalid == ()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("", None), ("-1", None), ("abc", None), (" 7 ", 7), ("1.0", None), (5, None)],
)
def test_parse_age_malformed_returns_none(value, expected) -> None:
    assert parse_age(value) == expected


def test_parse_age_accepts_digits_and_clamps() -> None:
    assert parse_age("42") == 42
    assert parse_age("0") == 0
    assert parse_age("99999999999999") == MAX_DELTA_SECONDS


# --- freshness lifetime ------------------------------------------------------


def test_s_maxage_overrides_max_age_for_shared_cache_only() -> None:
    cc = parse_cache_control("max-age=60, s-maxage=600")
    assert freshness_lifetime(cc, shared=True) == 600
    assert freshness_lifetime(cc, shared=False) == 60


def test_lifetime_falls_back_to_max_age_and_none() -> None:
    assert freshness_lifetime(parse_cache_control("max-age=5"), shared=True) == 5
    assert freshness_lifetime(parse_cache_control("no-cache"), shared=True) is None


# --- current age -------------------------------------------------------------


def test_current_age_without_age_header() -> None:
    # Response received at t=100 with Date=100, now=110 -> 10s resident.
    assert current_age(None, 100, 100, 100, 110) == 10


def test_current_age_uses_age_header_when_larger_than_apparent_age() -> None:
    # Age header says 50s; apparent age is 0; resident time 5s.
    assert current_age(50, 100, 100, 100, 105) == 55


def test_current_age_clamps_clock_skew() -> None:
    # Date is in the future relative to response_time: apparent age clamped to 0.
    assert current_age(None, 200, 100, 100, 100) == 0


# --- decisions ---------------------------------------------------------------


def test_fresh_response_is_stored() -> None:
    cc = parse_cache_control("max-age=60")
    assert decide_action(cc, 10, shared=False) == STORE_FRESH
    assert decide_action(cc, 60, shared=False) == REVALIDATE


def test_s_maxage_override_changes_decision_for_shared_cache() -> None:
    cc = parse_cache_control("max-age=10, s-maxage=100")
    assert decide_action(cc, 50, shared=True) == STORE_FRESH
    assert decide_action(cc, 50, shared=False) == REVALIDATE


def test_no_store_takes_precedence_over_freshness() -> None:
    cc = parse_cache_control("max-age=600, no-store")
    assert decide_action(cc, 0, shared=False) == BYPASS
    req = parse_cache_control("no-store")
    fresh = parse_cache_control("max-age=600")
    assert decide_action(fresh, 0, shared=True, request=req) == BYPASS


def test_no_store_beats_stale_while_revalidate() -> None:
    cc = parse_cache_control("max-age=1, stale-while-revalidate=100, no-store")
    assert decide_action(cc, 5, shared=False) == BYPASS


def test_private_response_bypasses_shared_cache_only() -> None:
    cc = parse_cache_control("max-age=60, private")
    assert decide_action(cc, 1, shared=True) == BYPASS
    assert decide_action(cc, 1, shared=False) == STORE_FRESH


def test_no_cache_forces_revalidation() -> None:
    assert decide_action(parse_cache_control("max-age=60, no-cache"), 1, shared=False) == REVALIDATE
    req = parse_cache_control("no-cache")
    assert decide_action(parse_cache_control("max-age=60"), 1, shared=False, request=req) == REVALIDATE


def test_stale_while_revalidate_serves_stale_within_window() -> None:
    cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
    assert decide_action(cc, 10, shared=False) == SERVE_STALE
    assert decide_action(cc, 40, shared=False) == SERVE_STALE
    assert decide_action(cc, 41, shared=False) == REVALIDATE


def test_stale_while_revalidate_needs_freshness_lifetime() -> None:
    cc = parse_cache_control("stale-while-revalidate=30")
    assert decide_action(cc, 5, shared=False) == REVALIDATE


def test_request_max_age_limits_freshness_and_stale_serving() -> None:
    resp = parse_cache_control("max-age=100, stale-while-revalidate=100")
    req = parse_cache_control("max-age=20")
    assert decide_action(resp, 10, shared=False, request=req) == STORE_FRESH
    assert decide_action(resp, 30, shared=False, request=req) == REVALIDATE


def test_malformed_response_without_lifetime_revalidates() -> None:
    cc = parse_cache_control("max-age=-1, stale-while-revalidate=abc")
    assert decide_action(cc, 0, shared=False) == REVALIDATE


def test_decision_is_deterministic_and_returns_known_action() -> None:
    cc = parse_cache_control("max-age=10")
    results = {decide_action(cc, a, shared=True) for a in range(0, 30)}
    assert results <= set(ACTIONS)
    assert decide_action(cc, 3, shared=True) == decide_action(cc, 3, shared=True)


def test_empty_response_directives_revalidate() -> None:
    assert decide_action(CacheControl(), 0, shared=True) == REVALIDATE
