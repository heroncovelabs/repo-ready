"""Tests for the Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d26o7c_199 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)


def test_parses_all_directives_case_insensitively() -> None:
    parsed = parse_cache_control(
        'MAX-AGE=60, S-MaxAge="120", No-Cache, NO-STORE, '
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


def test_absent_header_and_multiple_lines() -> None:
    assert parse_cache_control(None) == CacheControl()
    assert parse_cache_control("") == CacheControl()
    assert parse_cache_control(["max-age=5", "no-store"]) == CacheControl(max_age=5, no_store=True)


def test_quoted_commas_and_unterminated_quotes() -> None:
    assert parse_cache_control('ext="a, no-store", max-age=1') == CacheControl(max_age=1)
    assert parse_cache_control('ext="a, no-store').no_store
    assert parse_cache_control('max-age="60').invalid == ("max-age",)


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "", "+5", "\u0661"])
def test_malformed_delta_is_rejected(value: str) -> None:
    header = f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}"
    parsed = parse_cache_control(header)
    assert parsed.max_age is None
    assert parsed.s_maxage is None
    assert parsed.stale_while_revalidate is None
    assert parsed.invalid == ("max-age", "s-maxage", "stale-while-revalidate")
    assert evaluate_cache(header, header, shared=True).action == REVALIDATE


def test_first_occurrence_wins_and_huge_values_are_capped() -> None:
    assert parse_cache_control("max-age=x, max-age=60").max_age is None
    assert parse_cache_control("max-age=1, max-age=60").max_age == 1
    assert parse_cache_control("max-age=" + "9" * 10_000).max_age == MAX_DELTA_SECONDS


@pytest.mark.parametrize("header", [5, [b"no-store"]])
def test_non_string_header_raises(header: object) -> None:
    with pytest.raises(TypeError):
        parse_cache_control(header)  # type: ignore[arg-type]


def test_s_maxage_overrides_max_age_only_when_shared() -> None:
    response = parse_cache_control("max-age=10, s-maxage=100")
    assert freshness_lifetime(response, shared=True) == 100
    assert freshness_lifetime(response) == 10
    assert evaluate_cache("max-age=10, s-maxage=100", current_age=50, shared=True).action == (
        STORE_FRESH
    )
    assert evaluate_cache("max-age=10, s-maxage=100", current_age=50).action == REVALIDATE


@pytest.mark.parametrize(
    ("response", "request_header"),
    [
        ("no-store, max-age=60, no-cache", None),
        ("max-age=60, stale-while-revalidate=60", "no-store, no-cache"),
    ],
)
def test_no_store_takes_precedence(response: str, request_header: str | None) -> None:
    assert evaluate_cache(response, request_header).action == BYPASS


def test_private_and_public() -> None:
    assert evaluate_cache("private, max-age=60", shared=True).action == BYPASS
    assert evaluate_cache("private, max-age=60").action == STORE_FRESH
    assert evaluate_cache("public, max-age=60", shared=True).action == STORE_FRESH


@pytest.mark.parametrize(
    ("age", "action"),
    [(59, STORE_FRESH), (60, SERVE_STALE), (89, SERVE_STALE), (90, REVALIDATE)],
)
def test_stale_while_revalidate_window(age: int, action: str) -> None:
    decision = evaluate_cache("max-age=60, stale-while-revalidate=30", current_age=age)
    assert decision.action == action
    assert decision.freshness_lifetime == 60
    assert decision.current_age == age


@pytest.mark.parametrize("extra", ["must-revalidate", "proxy-revalidate", "s-maxage=60"])
def test_shared_cache_may_not_serve_stale(extra: str) -> None:
    header = f"max-age=60, stale-while-revalidate=30, {extra}"
    assert evaluate_cache(header, current_age=70, shared=True).action == REVALIDATE


def test_request_directives() -> None:
    header = "max-age=60, stale-while-revalidate=30"
    assert evaluate_cache(header, "no-cache").action == REVALIDATE
    assert evaluate_cache(header, "max-age=10", current_age=10).action == STORE_FRESH
    assert evaluate_cache(header, "max-age=10", current_age=11).action == REVALIDATE
    assert evaluate_cache(header, "max-age=100", current_age=70).action == REVALIDATE
    assert evaluate_cache("no-cache, max-age=60").action == REVALIDATE


def test_immutable_ignores_reload_only_while_fresh_in_private_cache() -> None:
    header = "max-age=60, immutable"
    reload = "max-age=0"
    assert evaluate_cache(header, reload, current_age=5).action == STORE_FRESH
    assert evaluate_cache(header, reload, current_age=60).action == REVALIDATE
    assert evaluate_cache(header, reload, current_age=5, shared=True).action == REVALIDATE
    assert evaluate_cache(header, "no-cache", current_age=5).action == REVALIDATE


def test_current_age_follows_rfc_formula() -> None:
    # apparent age 102 - 90 = 12; corrected age 5 + 2 = 7; resident 20.
    assert (
        compute_current_age(
            now=122, response_time=102, request_time=100, date_value=90, age_value="5"
        )
        == 32
    )
    # corrected age 50 + 2 = 52 beats apparent age 12.
    assert (
        compute_current_age(
            now=122, response_time=102, request_time=100, date_value=90, age_value=50
        )
        == 72
    )


@pytest.mark.parametrize("age_value", [None, "-5", "1.5", "old", -5])
def test_current_age_ignores_malformed_age_and_clock_skew(age_value: object) -> None:
    age = compute_current_age(
        now=90,
        response_time=100,
        request_time=110,
        date_value=200,
        age_value=age_value,  # type: ignore[arg-type]
    )
    assert age == 0


@pytest.mark.parametrize(
    ("value", "error"),
    [(-1, ValueError), (float("nan"), ValueError), ("1", TypeError), (True, TypeError)],
)
def test_invalid_current_age_raises(value: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        evaluate_cache("max-age=60", current_age=value)  # type: ignore[arg-type]


def test_invalid_times_raise() -> None:
    with pytest.raises(TypeError):
        compute_current_age(now="1", response_time=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_current_age(now=1, response_time=float("inf"))
