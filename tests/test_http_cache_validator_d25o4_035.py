"""Tests for the RFC 9111 Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d25o4_035 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


def test_parses_all_directives_case_insensitively() -> None:
    parsed = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
    )
    assert parsed == CacheControl(
        max_age=60,
        s_maxage=120,
        stale_while_revalidate=30,
        no_cache=True,
        no_store=True,
        immutable=True,
        private=True,
        public=True,
    )


def test_parses_quoted_values_and_multiple_lines() -> None:
    parsed = parse_cache_control(['private="a, no-store"', 'max-age="5", x-other=1'])
    assert parsed == CacheControl(max_age=5, private=True)


def test_unterminated_quote_keeps_later_directives() -> None:
    assert parse_cache_control('private="a, no-store').no_store


@pytest.mark.parametrize("header", [None, "", " , ,", []])
def test_empty_headers(header: object) -> None:
    assert parse_cache_control(header) == CacheControl()


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "", "+5", "1 0", '"', "\u0663"])
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_delta_is_rejected(name: str, value: str) -> None:
    parsed = parse_cache_control(f"{name}={value}")
    assert parsed == CacheControl(invalid=(name,))


def test_missing_argument_and_conflicting_repeats_are_invalid() -> None:
    assert parse_cache_control("max-age").invalid == ("max-age",)
    assert parse_cache_control("max-age=1, max-age=2").invalid == ("max-age",)
    assert parse_cache_control("max-age=1, max-age=1").max_age == 1


def test_huge_delta_is_capped() -> None:
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == MAX_DELTA_SECONDS


@pytest.mark.parametrize("header", [5, [b"no-store"]])
def test_wrong_header_type(header: object) -> None:
    with pytest.raises(TypeError):
        parse_cache_control(header)


def test_s_maxage_overrides_max_age_only_when_shared() -> None:
    header = "max-age=10, s-maxage=100"
    shared = decide(header, shared=True, now=50)
    private = decide(header, shared=False, now=50)
    assert (shared.action, shared.freshness_lifetime) == (CacheAction.STORE_FRESH, 100)
    assert (private.action, private.freshness_lifetime) == (CacheAction.REVALIDATE, 10)


def test_expires_fallback_and_precedence() -> None:
    empty = CacheControl()
    assert freshness_lifetime(empty, date=100, expires=160) == 60
    assert freshness_lifetime(empty, date=100, expires=50) == 0
    assert freshness_lifetime(empty, expires=160) == 0
    assert freshness_lifetime(CacheControl(max_age=5), date=100, expires=160) == 5
    assert decide("", response_time=100, expires=160).freshness_lifetime == 60


def test_malformed_lifetime_is_stale() -> None:
    bad_max = decide("max-age=-5", date=0, expires=100)
    assert (bad_max.action, bad_max.freshness_lifetime) == (CacheAction.REVALIDATE, 0)
    bad_shared = decide("s-maxage=x, max-age=60", shared=True)
    assert bad_shared.action is CacheAction.REVALIDATE
    assert decide("s-maxage=x, max-age=60").action is CacheAction.STORE_FRESH


def test_current_age_calculation() -> None:
    # apparent = 105 - 100 = 5; corrected = 10 + 2 = 12; resident = 20
    assert (
        current_age(
            age="10", date=100, request_time=103, response_time=105, now=125
        )
        == 32
    )
    # apparent age (50) dominates
    assert current_age(age=1, date=100, response_time=150) == 50


def test_current_age_clamps_clock_skew() -> None:
    assert current_age(date=200, request_time=150, response_time=100, now=50) == 0


@pytest.mark.parametrize("age", ["-3", "2.5", "old", "", -3])
def test_malformed_age_header_is_ignored(age: object) -> None:
    assert current_age(age=age, now=4) == 4


def test_first_age_member_wins() -> None:
    assert current_age(age="7, 100") == 7


@pytest.mark.parametrize(
    "kwargs", [{"now": 1.5}, {"date": "x"}, {"response_time": True}, {"age": 1.0}]
)
def test_wrong_time_types(kwargs: dict) -> None:
    with pytest.raises(TypeError):
        current_age(**kwargs)


@pytest.mark.parametrize(
    ("response", "request_header"),
    [
        ("no-store, max-age=60, immutable", None),
        ("no-cache, no-store", None),
        ("max-age=60", "no-store, no-cache"),
    ],
)
def test_no_store_takes_precedence(response: str, request_header: str | None) -> None:
    decision = decide(response, request_cache_control=request_header)
    assert decision.action is CacheAction.BYPASS


def test_private_depends_on_cache_type() -> None:
    assert decide("private, max-age=60", shared=True).action is CacheAction.BYPASS
    assert decide("private, max-age=60").action is CacheAction.STORE_FRESH


def test_no_cache_revalidates() -> None:
    assert decide("no-cache, max-age=60").action is CacheAction.REVALIDATE
    forced = decide("max-age=60, immutable", request_cache_control="no-cache")
    assert forced.action is CacheAction.REVALIDATE


@pytest.mark.parametrize(
    ("now", "action"),
    [
        (9, CacheAction.STORE_FRESH),
        (10, CacheAction.SERVE_STALE),
        (39, CacheAction.SERVE_STALE),
        (40, CacheAction.REVALIDATE),
    ],
)
def test_stale_while_revalidate_window(now: int, action: CacheAction) -> None:
    assert decide("max-age=10, stale-while-revalidate=30", now=now).action is action


@pytest.mark.parametrize(
    "directive", ["must-revalidate", "proxy-revalidate", "s-maxage=10"]
)
def test_stale_forbidden_in_shared_cache(directive: str) -> None:
    header = f"max-age=10, stale-while-revalidate=30, {directive}"
    assert decide(header, shared=True, now=20).action is CacheAction.REVALIDATE


def test_request_max_age() -> None:
    reload = decide("max-age=60", request_cache_control="max-age=0", now=1)
    assert reload.action is CacheAction.REVALIDATE
    immutable = decide(
        "max-age=60, immutable", request_cache_control="max-age=0", now=1
    )
    assert immutable.action is CacheAction.STORE_FRESH
    stale = decide(
        "max-age=10, stale-while-revalidate=30",
        request_cache_control="max-age=100",
        now=20,
    )
    assert stale.action is CacheAction.REVALIDATE


def test_action_values() -> None:
    assert [action.value for action in CacheAction] == [
        "store_fresh",
        "revalidate",
        "serve_stale",
        "bypass",
    ]
