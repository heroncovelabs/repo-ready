"""Tests for the RFC 9111 Cache-Control decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_m23_c05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheDirectives,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_age_value,
    parse_cache_control,
)


def test_parse_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
    )
    assert parsed == CacheDirectives(
        max_age=60,
        s_maxage=120,
        stale_while_revalidate=30,
        no_cache=True,
        no_store=True,
        immutable=True,
        private=True,
        public=True,
    )


def test_parse_quoted_values_and_multiple_lines():
    parsed = parse_cache_control(
        ['private="Set-Cookie, no-store", max-age="5"', "immutable, x-other=1"]
    )
    assert parsed == CacheDirectives(max_age=5, private=True, immutable=True)


def test_unterminated_quote_does_not_hide_later_directives():
    parsed = parse_cache_control('max-age="5, no-store')
    assert parsed.no_store is True
    assert parsed.max_age is None


@pytest.mark.parametrize("header", [None, "", " , ,", []])
def test_parse_empty(header):
    assert parse_cache_control(header) == CacheDirectives()


@pytest.mark.parametrize("header", [5, b"no-store", ["no-store", None]])
def test_parse_rejects_non_text(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
@pytest.mark.parametrize("value", ["=-1", "=1.5", "=abc", "=+3", "=", "", "=\u0663"])
def test_malformed_delta_is_rejected(name, value):
    parsed = parse_cache_control(name + value)
    assert parsed == CacheDirectives(malformed=(name + value,))
    result = decide_cache_action(name + value, current_age=0, shared=True)
    assert (result.action, result.freshness_lifetime) == (REVALIDATE, 0)


def test_first_duplicate_wins():
    assert parse_cache_control("max-age=5, max-age=9").max_age == 5
    assert parse_cache_control("max-age=-5, max-age=9").max_age is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0),
        ("007", 7),
        (-1, None),
        (1.0, None),
        (True, None),
        (None, None),
        ("9" * 5000, 2**31),
        (2**40, 2**31),
    ],
)
def test_parse_age_value(value, expected):
    assert parse_age_value(value) == expected


def test_s_maxage_overrides_max_age_only_when_shared():
    header = "max-age=10, s-maxage=100"
    parsed = parse_cache_control(header)
    assert compute_freshness_lifetime(parsed, shared=True) == 100
    assert compute_freshness_lifetime(parsed, shared=False) == 10
    assert decide_cache_action(header, current_age=50, shared=True).action == STORE_FRESH
    assert decide_cache_action(header, current_age=50, shared=False).action == REVALIDATE


def test_malformed_s_maxage_falls_back_to_max_age():
    parsed = parse_cache_control("s-maxage=-1, max-age=10")
    assert compute_freshness_lifetime(parsed, shared=True) == 10


@pytest.mark.parametrize(
    ("response", "request_header"),
    [
        ("no-store, max-age=100, no-cache", None),
        ("max-age=100", "No-Store, no-cache"),
        ("max-age=0, stale-while-revalidate=100, no-store", None),
    ],
)
def test_no_store_precedence(response, request_header):
    result = decide_cache_action(response, request_header, current_age=1, shared=False)
    assert result.action == BYPASS


def test_private_bypasses_only_shared_cache():
    header = "private, max-age=10"
    assert decide_cache_action(header, current_age=0, shared=True).action == BYPASS
    assert decide_cache_action(header, current_age=0, shared=False).action == STORE_FRESH


@pytest.mark.parametrize(
    ("age", "action"),
    [(9, STORE_FRESH), (10, SERVE_STALE), (14, SERVE_STALE), (15, REVALIDATE)],
)
def test_stale_while_revalidate_window(age, action):
    result = decide_cache_action(
        "max-age=10, stale-while-revalidate=5", current_age=age, shared=False
    )
    assert (result.action, result.freshness_lifetime, result.current_age) == (
        action,
        10,
        age,
    )


@pytest.mark.parametrize(
    ("extra", "shared"),
    [("must-revalidate", False), ("proxy-revalidate", True), ("s-maxage=10", True)],
)
def test_stale_forbidden_by_response(extra, shared):
    header = f"max-age=10, stale-while-revalidate=50, {extra}"
    assert decide_cache_action(header, current_age=20, shared=shared).action == REVALIDATE


@pytest.mark.parametrize("request_header", ["no-cache", "max-age=4", "max-age=100"])
def test_request_blocks_serving_stale(request_header):
    result = decide_cache_action(
        "max-age=1, stale-while-revalidate=50",
        request_header,
        current_age=5,
        shared=False,
    )
    assert result.action == REVALIDATE


def test_request_max_age_and_immutable():
    def action(response, request_header):
        return decide_cache_action(
            response, request_header, current_age=5, shared=False
        ).action

    assert action("max-age=10", "max-age=5") == STORE_FRESH
    assert action("max-age=10", "max-age=0") == REVALIDATE
    assert action("max-age=10, immutable", "max-age=0") == STORE_FRESH
    assert action("max-age=10, immutable", "max-age=4") == REVALIDATE
    assert action("max-age=1, immutable", "max-age=0") == REVALIDATE
    assert action("max-age=10, no-cache", None) == REVALIDATE


def test_current_age_formula():
    # apparent = 105 - 90 = 15; corrected = 3 + 5 = 8; resident = 20
    assert (
        compute_current_age(
            request_time=100,
            response_time=105,
            now=125,
            date_value=90,
            age_value="3",
        )
        == 35
    )
    # Age header dominates: corrected = 30 + 5 = 35; resident = 20
    assert (
        compute_current_age(
            request_time=100, response_time=105, now=125, age_value="30"
        )
        == 55
    )


def test_current_age_ignores_malformed_age_and_future_date():
    age = compute_current_age(
        request_time=100,
        response_time=100,
        now=110,
        date_value=500,
        age_value="-7",
    )
    assert age == 10


@pytest.mark.parametrize(
    ("times", "error"),
    [
        ({"request_time": 2, "response_time": 1, "now": 3}, ValueError),
        ({"request_time": 1, "response_time": 3, "now": 2}, ValueError),
        ({"request_time": -1, "response_time": 1, "now": 2}, ValueError),
        ({"request_time": 1.0, "response_time": 1, "now": 2}, TypeError),
    ],
)
def test_current_age_rejects_bad_times(times, error):
    with pytest.raises(error):
        compute_current_age(**times)


@pytest.mark.parametrize(("age", "error"), [(-1, ValueError), ("1", TypeError)])
def test_decide_rejects_bad_age(age, error):
    with pytest.raises(error):
        decide_cache_action("max-age=1", current_age=age, shared=True)
