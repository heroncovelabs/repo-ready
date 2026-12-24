"""Tests for the RFC 9111 Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_m23_d05 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)


def decide(response, request=None, *, age=0, shared=False):
    return evaluate_cache(
        response, request, shared=shared, now=1000 + age, response_time=1000
    )


def test_parses_directives_case_insensitively():
    parsed = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        'Stale-While-Revalidate="30", IMMUTABLE, Private, PUBLIC'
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


def test_parses_field_lines_quotes_and_duplicates():
    parsed = parse_cache_control(
        ['private="Set-Cookie, no-store", max-age=5', "max-age=9, unknown=1"]
    )
    assert parsed == CacheControl(max_age=5, private=True)
    assert parse_cache_control(None) == CacheControl()
    assert parse_cache_control("") == CacheControl()


def test_unterminated_or_stray_quote_keeps_later_directives():
    assert parse_cache_control('x="abc, no-store').no_store
    assert parse_cache_control('x", no-store, y"').no_store


@pytest.mark.parametrize(
    "value", ["-1", "1.5", "abc", "", "+5", "1 5", '"', "\u0663"]
)
@pytest.mark.parametrize(
    "name", ["max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"]
)
def test_malformed_delta_seconds_are_rejected(name, value):
    assert parse_cache_control(f"{name}={value}") == CacheControl(invalid=(name,))


def test_missing_value_and_huge_value():
    assert parse_cache_control("max-age").invalid == ("max-age",)
    huge = parse_cache_control("max-age=" + "9" * 5000)
    assert huge.max_age == MAX_DELTA_SECONDS


@pytest.mark.parametrize("header", [5, b"no-store", ["no-cache", None]])
def test_non_string_header_raises(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


def test_s_maxage_overrides_max_age_only_in_shared_caches():
    header = "max-age=60, s-maxage=600"
    shared = decide(header, age=100, shared=True)
    private = decide(header, age=100)
    assert (shared.action, shared.freshness_lifetime) == ("store_fresh", 600)
    assert (private.action, private.freshness_lifetime) == ("revalidate", 60)


def test_malformed_lifetime_is_stale():
    response = parse_cache_control("s-maxage=-1, max-age=60")
    assert freshness_lifetime(response, shared=True) == 0
    assert freshness_lifetime(response) == 60
    assert decide("max-age=abc").action == "revalidate"


def test_expires_fallback():
    empty = CacheControl()
    assert freshness_lifetime(empty, date_value=100, expires_value=160) == 60
    assert freshness_lifetime(empty, date_value=160, expires_value=100) == 0
    assert freshness_lifetime(empty) == 0
    decision = evaluate_cache(None, now=1010, response_time=1000, expires_value=1060)
    assert (decision.action, decision.freshness_lifetime) == ("store_fresh", 60)


def test_current_age_follows_rfc_formula():
    # apparent 10, corrected 5 + 2 = 7, resident 20
    assert current_age(
        now=1022, response_time=1002, request_time=1000, date_value=992, age_header="5"
    ) == 30
    # corrected 50 + 2 = 52 beats apparent 10
    assert current_age(
        now=1022,
        response_time=1002,
        request_time=1000,
        date_value=992,
        age_header="50, 3",
    ) == 72


@pytest.mark.parametrize("age_header", ["-5", "1.5", "soon", "", -5, None])
def test_malformed_age_header_is_ignored(age_header):
    assert current_age(now=10, response_time=0, age_header=age_header) == 10


def test_clock_skew_is_never_negative():
    assert current_age(now=5, response_time=10, request_time=20, date_value=50) == 0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"now": "1", "response_time": 0}, TypeError),
        ({"now": 1, "response_time": True}, TypeError),
        ({"now": float("nan"), "response_time": 0}, ValueError),
        ({"now": 1, "response_time": 0, "age_header": 1.5}, TypeError),
    ],
)
def test_invalid_times_raise(kwargs, error):
    with pytest.raises(error):
        current_age(**kwargs)


@pytest.mark.parametrize(
    ("response", "request_header"),
    [
        ("no-store, max-age=60, stale-while-revalidate=60", None),
        ("no-cache, no-store", None),
        ("max-age=60", "no-store, no-cache"),
    ],
)
def test_no_store_takes_precedence(response, request_header):
    for shared in (False, True):
        assert decide(response, request_header, shared=shared).action == "bypass"


def test_private_bypasses_only_shared_caches():
    assert decide("private, max-age=60", shared=True).action == "bypass"
    assert decide("private, max-age=60").action == "store_fresh"


@pytest.mark.parametrize(
    ("age", "action"),
    [(59, "store_fresh"), (60, "serve_stale"), (90, "serve_stale"), (91, "revalidate")],
)
def test_stale_while_revalidate_window(age, action):
    assert decide("max-age=60, stale-while-revalidate=30", age=age).action == action


@pytest.mark.parametrize("directive", ["must-revalidate", "no-cache"])
def test_directives_forbidding_stale(directive):
    header = f"max-age=60, stale-while-revalidate=30, {directive}"
    assert decide(header, age=70).action == "revalidate"


@pytest.mark.parametrize("directive", ["proxy-revalidate", "s-maxage=60"])
def test_shared_only_stale_prohibitions(directive):
    header = f"max-age=60, stale-while-revalidate=30, {directive}"
    assert decide(header, age=70, shared=True).action == "revalidate"
    assert decide(header, age=70).action == "serve_stale"


@pytest.mark.parametrize(
    ("request_header", "age", "action"),
    [
        ("no-cache", 0, "revalidate"),
        ("max-age=10", 11, "revalidate"),
        ("min-fresh=30", 31, "revalidate"),
        ("min-fresh=30", 30, "store_fresh"),
        ("max-stale=10", 70, "serve_stale"),
        ("max-stale=10", 71, "revalidate"),
        ("max-stale", 5000, "serve_stale"),
        ("max-stale=-1", 70, "revalidate"),
        ("max-age=-1", 30, "store_fresh"),
    ],
)
def test_request_directives(request_header, age, action):
    assert decide("max-age=60", request_header, age=age).action == action


def test_immutable_ignores_reload_only_while_fresh():
    header = "max-age=60, immutable"
    assert decide(header, "max-age=0", age=5).action == "store_fresh"
    assert decide(header, "max-age=0", age=60).action == "revalidate"
    assert decide(header, "no-cache", age=5).action == "revalidate"
    assert decide("max-age=60", "max-age=0", age=5).action == "revalidate"
