"""Tests for the Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_m23_b05 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
)


def decide(response, request=None, *, age=0, shared=False):
    return decide_cache_action(request, response, current_age=age, shared=shared)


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


@pytest.mark.parametrize("header", [None, "", " , ,", "x-unknown=1"])
def test_empty_or_unknown_headers(header):
    assert parse_cache_control(header) == CacheControl()


def test_quoted_values_and_first_occurrence():
    parsed = parse_cache_control('max-age="5", max-age=9, ext="a, no-store"')
    assert parsed == CacheControl(max_age=5)


def test_unterminated_quote_does_not_hide_directives():
    assert parse_cache_control('ext="abc, no-store').no_store


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "", "+3", "\u0663"])
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_age_directives_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}, public")
    assert parsed == CacheControl(public=True, invalid=(name,))


def test_missing_value_and_malformed_first_occurrence():
    parsed = parse_cache_control("max-age, max-age=10")
    assert parsed.max_age is None
    assert parsed.invalid == ("max-age",)


def test_huge_value_is_capped():
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == MAX_DELTA_SECONDS


def test_non_string_header_raises():
    with pytest.raises(TypeError):
        parse_cache_control(b"no-store")


def test_s_maxage_overrides_only_in_shared_cache():
    response = "max-age=10, s-maxage=100"
    assert decide(response, age=50, shared=True).action == "store_fresh"
    assert decide(response, age=50, shared=True).freshness_lifetime == 100
    assert decide(response, age=50).action == "revalidate"
    assert decide(response, age=50).freshness_lifetime == 10


def test_expires_fallback_and_default():
    empty = CacheControl()
    assert compute_freshness_lifetime(empty, shared=False) == 0
    assert compute_freshness_lifetime(empty, shared=False, expires=150, date=100) == 50
    assert compute_freshness_lifetime(empty, shared=False, expires=50, date=100) == 0
    assert (
        compute_freshness_lifetime(
            CacheControl(max_age=7), shared=True, expires=150, date=100
        )
        == 7
    )


def test_current_age_follows_rfc_formula():
    # apparent = 10, corrected = 5 + 2 = 7, resident = 30
    assert (
        compute_current_age(
            now=140, response_time=110, request_time=108, date_value=100, age_value="5"
        )
        == 40
    )
    # corrected = 50 + 2 = 52 exceeds apparent
    assert (
        compute_current_age(
            now=140, response_time=110, request_time=108, date_value=100, age_value=50
        )
        == 82
    )


@pytest.mark.parametrize("age_value", [None, "-5", "1.5", "x", -5, 2.5, True])
def test_current_age_ignores_malformed_age(age_value):
    assert compute_current_age(now=20, response_time=10, age_value=age_value) == 10


def test_current_age_clock_skew_and_bad_timestamp():
    assert compute_current_age(now=5, response_time=10, date_value=20) == 0
    with pytest.raises(TypeError):
        compute_current_age(now=1.5, response_time=1)


@pytest.mark.parametrize(
    ("request_header", "response"),
    [
        (None, "no-store, max-age=100, stale-while-revalidate=100"),
        (None, "no-cache, no-store"),
        ("no-store", "max-age=100"),
    ],
)
def test_no_store_takes_precedence(request_header, response):
    assert decide(response, request_header).action == "bypass"


def test_private_bypasses_shared_cache_only():
    assert decide("private, max-age=10", shared=True).action == "bypass"
    assert decide("private, max-age=10").action == "store_fresh"


def test_no_cache_revalidates():
    assert decide("no-cache, max-age=10").action == "revalidate"
    assert decide("max-age=10", "No-Cache").action == "revalidate"


@pytest.mark.parametrize(
    ("age", "action"),
    [
        (9, "store_fresh"),
        (10, "serve_stale"),
        (14, "serve_stale"),
        (15, "revalidate"),
    ],
)
def test_stale_while_revalidate_window(age, action):
    assert decide("max-age=10, stale-while-revalidate=5", age=age).action == action


@pytest.mark.parametrize(
    ("directive", "shared"),
    [("must-revalidate", False), ("proxy-revalidate", True), ("s-maxage=10", True)],
)
def test_directives_forbidding_stale(directive, shared):
    response = f"max-age=10, stale-while-revalidate=50, {directive}"
    assert decide(response, age=20, shared=shared).action == "revalidate"


def test_request_max_age():
    assert decide("max-age=100", "max-age=10", age=10).action == "store_fresh"
    assert decide("max-age=100", "max-age=10", age=11).action == "revalidate"
    swr = "max-age=10, stale-while-revalidate=50"
    assert decide(swr, "max-age=60", age=20).action == "revalidate"


def test_immutable_ignores_reload_only_while_fresh():
    response = "max-age=100, immutable"
    assert decide(response, "max-age=0", age=5).action == "store_fresh"
    assert decide(response, "max-age=0", age=100).action == "revalidate"
    assert decide(response, "no-cache", age=5).action == "revalidate"


def test_malformed_headers_do_not_crash_decision():
    result = decide("max-age=-1, s-maxage=abc", "max-age=??", shared=True)
    assert (result.action, result.freshness_lifetime) == ("revalidate", 0)


def test_invalid_current_age():
    with pytest.raises(ValueError):
        decide("max-age=1", age=-1)
    with pytest.raises(TypeError):
        decide("max-age=1", age="1")
