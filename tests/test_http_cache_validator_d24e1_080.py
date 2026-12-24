"""Tests for the Cache-Control parser and freshness decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d24e1_080 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
)


def _decide(response, age=0, shared=False, request=None):
    return evaluate(
        response,
        request_header=request,
        shared=shared,
        request_time=1000,
        response_time=1000,
        now=1000 + age,
    )


def test_parses_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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


def test_parses_request_header_lines_quotes_and_duplicates():
    parsed = parse_cache_control(['max-age="5"', "max-age=9, no-cache, x-other=1"])
    assert parsed == CacheControl(max_age=5, no_cache=True)


def test_quoted_commas_do_not_create_directives():
    parsed = parse_cache_control('private="a, no-store", max-age=1')
    assert parsed == CacheControl(private=True, max_age=1)


def test_unterminated_quote_does_not_hide_no_store():
    parsed = parse_cache_control('max-age="5, no-store')
    assert parsed.no_store
    assert parsed.invalid == ("max-age",)


@pytest.mark.parametrize("header", [None, "", " , ,"])
def test_empty_headers(header):
    assert parse_cache_control(header) == CacheControl()


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "", "+5", "1_000", "\u0665"])
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_values_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}, public")
    assert parsed == CacheControl(public=True, invalid=(name,))


def test_missing_value_is_malformed():
    assert parse_cache_control("max-age").invalid == ("max-age",)


def test_huge_value_is_capped():
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == 2**31


@pytest.mark.parametrize("header", [5, [b"no-store"]])
def test_non_string_header_raises(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


def test_s_maxage_overrides_max_age_only_in_shared_cache():
    header = "max-age=10, s-maxage=100"
    shared = _decide(header, age=50, shared=True)
    private = _decide(header, age=50)
    assert (shared.action, shared.freshness_lifetime) == (STORE_FRESH, 100)
    assert (private.action, private.freshness_lifetime) == (REVALIDATE, 10)


def test_expires_fallback():
    response = CacheControl()
    assert freshness_lifetime(response, shared=False, date=100, expires=160) == 60
    assert freshness_lifetime(response, shared=False, date=100, expires=50) == 0
    assert freshness_lifetime(response, shared=False) == 0


def test_malformed_freshness_is_stale_despite_expires():
    decision = evaluate(
        "max-age=-5",
        shared=False,
        request_time=0,
        response_time=0,
        now=1,
        expires=500,
    )
    assert (decision.action, decision.freshness_lifetime) == (REVALIDATE, 0)


def test_current_age_formula():
    # apparent = 110 - 80 = 30; corrected = 40 + 10 = 50; resident = 25
    assert (
        current_age(
            request_time=100, response_time=110, now=135, date=80, age="40"
        )
        == 75
    )
    # apparent age wins: max(110 - 10, 0 + 10) + 25
    assert current_age(request_time=100, response_time=110, now=135, date=10) == 125


@pytest.mark.parametrize("age", ["-5", "1.5", "x", -5])
def test_malformed_age_header_is_ignored(age):
    assert current_age(request_time=0, response_time=0, now=7, age=age) == 7


@pytest.mark.parametrize(
    "value, error", [("1", TypeError), (True, TypeError), (float("nan"), ValueError)]
)
def test_invalid_times_raise(value, error):
    with pytest.raises(error):
        current_age(request_time=0, response_time=0, now=value)


@pytest.mark.parametrize(
    "response, request_header",
    [
        ("no-store, max-age=60, stale-while-revalidate=60", None),
        ("no-cache, no-store", None),
        ("max-age=60", "no-store, no-cache"),
    ],
)
def test_no_store_takes_precedence(response, request_header):
    assert _decide(response, request=request_header).action == BYPASS


def test_private_bypasses_only_shared_cache():
    assert _decide("private, max-age=60", shared=True).action == BYPASS
    assert _decide("private, max-age=60").action == STORE_FRESH


@pytest.mark.parametrize(
    "age, action",
    [(9, STORE_FRESH), (10, SERVE_STALE), (39, SERVE_STALE), (40, REVALIDATE)],
)
def test_stale_while_revalidate_window(age, action):
    header = "max-age=10, stale-while-revalidate=30"
    assert _decide(header, age=age).action == action


@pytest.mark.parametrize(
    "extra", ["must-revalidate", "proxy-revalidate", "s-maxage=10"]
)
def test_shared_cache_stale_prohibitions(extra):
    header = f"max-age=10, stale-while-revalidate=30, {extra}"
    assert _decide(header, age=20, shared=True).action == REVALIDATE


def test_no_cache_and_request_max_age_revalidate():
    assert _decide("no-cache, max-age=60").action == REVALIDATE
    assert _decide("max-age=60", request="no-cache").action == REVALIDATE
    assert _decide("max-age=60", age=6, request="max-age=5").action == REVALIDATE
    assert _decide("max-age=60", age=5, request="max-age=5").action == STORE_FRESH


def test_immutable_ignores_reload_while_fresh():
    header = "max-age=60, immutable"
    assert _decide(header, age=5, request="max-age=0").action == STORE_FRESH
    assert _decide(header, age=61, request="max-age=0").action == REVALIDATE
