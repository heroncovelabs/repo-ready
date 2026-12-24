"""Tests for the RFC 9111 Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_m23_d05 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheDirectives,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
)


def _action(response, age=0, *, request=None, shared=False):
    return decide_cache_action(request, response, current_age=age, shared=shared).action


def test_parse_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30,"
        " IMMUTABLE, Private, PUBLIC"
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


@pytest.mark.parametrize("header", [None, "", " , ,", "unknown=1"])
def test_parse_empty_or_unknown(header):
    assert parse_cache_control(header) == CacheDirectives()


def test_parse_quoted_values_and_duplicates():
    parsed = parse_cache_control('private="Set-Cookie, no-store", max-age="5", max-age=9')
    assert parsed.private
    assert not parsed.no_store
    assert parsed.max_age == 5


def test_unterminated_quote_does_not_hide_later_directives():
    parsed = parse_cache_control('max-age="5, no-store')
    assert parsed.no_store
    assert parsed.invalid == ("max-age",)


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "", "+5", "1e3", "\u0665"])
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_seconds_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}")
    assert parsed == CacheDirectives(invalid=(name,))


def test_missing_value_is_invalid():
    assert parse_cache_control("max-age").invalid == ("max-age",)


def test_huge_values_are_capped():
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == MAX_DELTA_SECONDS
    assert parse_cache_control("max-age=2147483649").max_age == MAX_DELTA_SECONDS
    assert parse_cache_control("max-age=0007").max_age == 7


def test_non_string_header_raises():
    with pytest.raises(TypeError):
        parse_cache_control(5)


def test_s_maxage_overrides_max_age_only_when_shared():
    header = "max-age=10, s-maxage=100"
    shared = decide_cache_action(None, header, current_age=50, shared=True)
    private = decide_cache_action(None, header, current_age=50, shared=False)
    assert (shared.action, shared.freshness_lifetime) == (STORE_FRESH, 100)
    assert (private.action, private.freshness_lifetime) == (REVALIDATE, 10)


def test_expires_is_the_fallback():
    empty = CacheDirectives()
    assert compute_freshness_lifetime(empty, shared=False, expires=160, date=100) == 60
    assert compute_freshness_lifetime(empty, shared=False, expires=50, date=100) == 0
    assert compute_freshness_lifetime(empty, shared=False, expires=160) == 0


@pytest.mark.parametrize(
    ("header", "shared"),
    [("max-age=-1", False), ("max-age=x", True), ("s-maxage=1.5, max-age=60", True)],
)
def test_malformed_freshness_means_stale(header, shared):
    parsed = parse_cache_control(header)
    assert compute_freshness_lifetime(parsed, shared=shared, expires=900, date=0) == 0
    assert _action(header, shared=shared) == REVALIDATE


def test_malformed_request_max_age_is_ignored():
    assert _action("max-age=60", 5, request="max-age=-1") == STORE_FRESH


def test_current_age_uses_the_larger_estimate_plus_residence():
    # apparent age 105 - 90 = 15; corrected age 3 + 5 = 8; residence 20
    assert compute_current_age(
        request_time=100, response_time=105, now=125, date=90, age_header="3"
    ) == 35
    # corrected age 50 + 5 = 55 beats apparent age 15
    assert compute_current_age(
        request_time=100, response_time=105, now=125, date=90, age_header="50, 7"
    ) == 75


@pytest.mark.parametrize("age_header", [None, "-4", "1.5", "old"])
def test_missing_or_malformed_age_header_is_ignored(age_header):
    age = compute_current_age(
        request_time=10, response_time=12, now=20, age_header=age_header
    )
    assert age == 10


def test_current_age_rejects_bad_times():
    with pytest.raises(ValueError):
        compute_current_age(request_time=10, response_time=9, now=20)
    with pytest.raises(ValueError):
        compute_current_age(request_time=1, response_time=2, now=1)
    with pytest.raises(TypeError):
        compute_current_age(request_time=1.0, response_time=2, now=3)


@pytest.mark.parametrize("age", [-1, 1.5, True])
def test_decide_rejects_bad_age(age):
    with pytest.raises((TypeError, ValueError)):
        _action("max-age=1", age)


@pytest.mark.parametrize(
    ("request_header", "response_header"),
    [
        (None, "no-store, max-age=60, immutable, stale-while-revalidate=60"),
        (None, "no-cache, NO-STORE"),
        ("no-store", "max-age=60"),
        ("no-cache", "no-store"),
    ],
)
def test_no_store_takes_precedence(request_header, response_header):
    assert _action(response_header, request=request_header) == BYPASS


def test_private_bypasses_only_shared_caches():
    assert _action("private, max-age=60", shared=True) == BYPASS
    assert _action("private, max-age=60") == STORE_FRESH
    assert _action("public, max-age=60", shared=True) == STORE_FRESH


@pytest.mark.parametrize(
    ("request_header", "response_header"),
    [(None, "no-cache, max-age=60"), ("no-cache", "max-age=60, immutable")],
)
def test_no_cache_revalidates(request_header, response_header):
    assert _action(response_header, request=request_header) == REVALIDATE


def test_request_max_age_and_immutable():
    assert _action("max-age=60", 5, request="max-age=0") == REVALIDATE
    assert _action("max-age=60, immutable", 5, request="max-age=0") == STORE_FRESH
    assert _action("max-age=1, immutable", 5, request="max-age=0") == REVALIDATE


@pytest.mark.parametrize(
    ("age", "expected"),
    [(59, STORE_FRESH), (60, SERVE_STALE), (90, SERVE_STALE), (91, REVALIDATE)],
)
def test_stale_while_revalidate_window(age, expected):
    assert _action("max-age=60, stale-while-revalidate=30", age) == expected


@pytest.mark.parametrize("window", ["0", "-30", "soon"])
def test_empty_or_malformed_window_never_serves_stale(window):
    assert _action(f"max-age=60, stale-while-revalidate={window}", 60) == REVALIDATE


@pytest.mark.parametrize(
    ("directive", "shared", "expected"),
    [
        ("must-revalidate", False, REVALIDATE),
        ("proxy-revalidate", True, REVALIDATE),
        ("proxy-revalidate", False, SERVE_STALE),
        ("s-maxage=60", True, REVALIDATE),
        ("s-maxage=60", False, SERVE_STALE),
    ],
)
def test_directives_that_forbid_stale(directive, shared, expected):
    header = f"max-age=60, stale-while-revalidate=30, {directive}"
    assert _action(header, 70, shared=shared) == expected
