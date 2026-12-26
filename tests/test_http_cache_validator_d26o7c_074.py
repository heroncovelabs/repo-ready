"""Tests for the Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d26o7c_074 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)


def _decide(response, request=None, *, shared=False, age=0, **kwargs):
    return evaluate_cache(
        response,
        request,
        shared=shared,
        request_time=1000,
        response_time=1000,
        now=1000 + age,
        **kwargs,
    )


def test_parses_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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


def test_parses_multiple_lines_quotes_and_first_duplicate():
    parsed = parse_cache_control(
        ['private="Set-Cookie, no-store", max-age="60"', "max-age=5, unknown=1"]
    )
    assert parsed == CacheControl(max_age=60, private=True)


@pytest.mark.parametrize("header", [None, "", " , ,", []])
def test_empty_headers(header):
    assert parse_cache_control(header) == CacheControl()


@pytest.mark.parametrize(
    "value", ["-1", "1.5", "abc", "", "+5", "1 0", "\u0662", '"60']
)
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_seconds_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}, public")
    assert parsed == CacheControl(public=True, invalid=(name,))


def test_missing_argument_is_invalid():
    assert parse_cache_control("max-age").invalid == ("max-age",)


def test_unmatched_quote_does_not_hide_no_store():
    assert parse_cache_control('max-age="60, no-store').no_store


@pytest.mark.parametrize("value", [str(MAX_DELTA_SECONDS + 1), "9" * 5000])
def test_large_values_are_capped(value):
    assert parse_cache_control(f"max-age={value}").max_age == MAX_DELTA_SECONDS


@pytest.mark.parametrize("header", [b"no-store", 5, ["no-store", 5]])
def test_wrong_header_type(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


def test_s_maxage_overrides_max_age_only_when_shared():
    header = "max-age=10, s-maxage=100"
    shared = _decide(header, shared=True, age=50)
    private = _decide(header, shared=False, age=50)
    assert (shared.action, shared.freshness_lifetime) == (CacheAction.STORE_FRESH, 100)
    assert (private.action, private.freshness_lifetime) == (CacheAction.REVALIDATE, 10)


def test_expires_fallback_and_precedence():
    empty = CacheControl()
    assert freshness_lifetime(empty, shared=False, expires=150, date_value=100) == 50
    assert freshness_lifetime(empty, shared=False, expires=50, date_value=100) == 0
    assert freshness_lifetime(empty, shared=True) == 0
    assert _decide("", expires=1060).freshness_lifetime == 60
    assert _decide("max-age=5", expires=1060).freshness_lifetime == 5
    assert _decide("max-age=-5", expires=1060).freshness_lifetime == 0
    with pytest.raises(ValueError):
        freshness_lifetime(empty, shared=False, expires=150)


def test_malformed_s_maxage_is_stale_only_when_shared():
    header = "max-age=60, s-maxage=x, stale-while-revalidate=90"
    assert _decide(header, shared=True).action is CacheAction.REVALIDATE
    assert _decide(header).action is CacheAction.STORE_FRESH


def test_current_age_follows_rfc_formula():
    # apparent = 110 - 100 = 10; corrected = 3 + (110 - 108) = 5; resident = 20
    assert (
        current_age(
            request_time=108,
            response_time=110,
            now=130,
            date_value=100,
            age_value="3",
        )
        == 30
    )
    # corrected = 40 + 2 = 42 beats apparent = 10
    assert (
        current_age(
            request_time=108,
            response_time=110,
            now=130,
            date_value=100,
            age_value=40,
        )
        == 62
    )


def test_current_age_clamps_clock_skew():
    assert current_age(request_time=20, response_time=10, now=5, date_value=50) == 0


@pytest.mark.parametrize("age_value", [-5, "-5", "1.5", "abc", ""])
def test_malformed_age_header_is_ignored(age_value):
    assert current_age(request_time=1, response_time=1, now=8, age_value=age_value) == 7


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"now": -1}, ValueError),
        ({"now": 1.5}, TypeError),
        ({"request_time": True}, TypeError),
        ({"date_value": -1}, ValueError),
        ({"age_value": 1.5}, TypeError),
    ],
)
def test_current_age_bad_arguments(kwargs, error):
    arguments = {"request_time": 1, "response_time": 1, "now": 1, **kwargs}
    with pytest.raises(error):
        current_age(**arguments)


@pytest.mark.parametrize(
    ("response", "request_header"),
    [
        ("no-store, max-age=60, immutable", None),
        ("max-age=60", "no-store"),
        ("no-cache, no-store", None),
        ("max-age=1, stale-while-revalidate=60, no-store", "no-cache"),
    ],
)
def test_no_store_takes_precedence(response, request_header):
    assert _decide(response, request_header, age=5).action is CacheAction.BYPASS


def test_private_bypasses_shared_cache_only():
    header = "private, public, max-age=60"
    assert _decide(header, shared=True).action is CacheAction.BYPASS
    assert _decide(header).action is CacheAction.STORE_FRESH


@pytest.mark.parametrize(
    ("response", "request_header"),
    [("no-cache, max-age=60", None), ("max-age=60", "no-cache")],
)
def test_no_cache_revalidates(response, request_header):
    assert _decide(response, request_header).action is CacheAction.REVALIDATE


@pytest.mark.parametrize(
    ("age", "action"),
    [
        (9, CacheAction.STORE_FRESH),
        (10, CacheAction.SERVE_STALE),
        (40, CacheAction.SERVE_STALE),
        (41, CacheAction.REVALIDATE),
    ],
)
def test_stale_while_revalidate_window(age, action):
    decision = _decide("max-age=10, stale-while-revalidate=30", age=age)
    assert (decision.action, decision.current_age) == (action, age)


@pytest.mark.parametrize(
    ("response", "shared"),
    [
        ("max-age=10, must-revalidate", False),
        ("max-age=10, proxy-revalidate", True),
        ("s-maxage=10", True),
        ("max-age=10, stale-while-revalidate=0", False),
        ("max-age=10, stale-while-revalidate=-3", False),
    ],
)
def test_stale_is_not_served(response, shared):
    header = [response, "stale-while-revalidate=60"]
    assert _decide(header, shared=shared, age=10).action is CacheAction.REVALIDATE


def test_request_max_age():
    header = "max-age=100, stale-while-revalidate=60"
    assert _decide(header, "max-age=5", age=5).action is CacheAction.STORE_FRESH
    assert _decide(header, "max-age=5", age=6).action is CacheAction.REVALIDATE
    assert _decide(header, "max-age=500", age=110).action is CacheAction.REVALIDATE
    assert _decide(header, "max-age=bad", age=6).action is CacheAction.STORE_FRESH


def test_immutable_ignores_reload_only_in_private_cache():
    header = "max-age=100, immutable"
    assert _decide(header, "max-age=0", age=5).action is CacheAction.STORE_FRESH
    assert (
        _decide(header, "max-age=0", shared=True, age=5).action
        is CacheAction.REVALIDATE
    )
    assert _decide(header, "max-age=0", age=100).action is CacheAction.REVALIDATE
