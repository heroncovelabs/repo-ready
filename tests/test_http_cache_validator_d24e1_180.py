"""Tests for the RFC 9111 Cache-Control decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d24e1_180 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    evaluate_cache,
    parse_cache_control,
)


def _action(response, request=None, *, shared=False, elapsed=0, **kwargs):
    return evaluate_cache(
        response,
        request,
        shared=shared,
        response_time=1000,
        now=1000 + elapsed,
        **kwargs,
    ).action


def test_parses_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, unknown=1"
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


def test_quoted_values_and_first_occurrence():
    parsed = parse_cache_control('private="a, no-store", max-age="5", max-age=9')
    assert parsed == CacheControl(max_age=5, private=True)


def test_absent_and_empty_headers():
    assert parse_cache_control(None) == CacheControl()
    assert parse_cache_control(" , ,") == CacheControl()


@pytest.mark.parametrize(
    "item",
    [
        "max-age=-1",
        "max-age=1.5",
        "max-age=abc",
        "max-age=",
        "max-age",
        "max-age=+5",
        's-maxage="10',
        "stale-while-revalidate=-3",
    ],
)
def test_malformed_age_directives_are_ignored(item):
    parsed = parse_cache_control(f"{item}, no-store")
    assert parsed == CacheControl(no_store=True, malformed=(item,))


def test_huge_values_are_capped():
    parsed = parse_cache_control("max-age=" + "9" * 10000)
    assert parsed.max_age == MAX_DELTA_SECONDS


def test_non_string_header_raises():
    with pytest.raises(TypeError):
        parse_cache_control(60)


def test_s_maxage_overrides_max_age_only_in_shared_cache():
    header = "max-age=60, s-maxage=600"
    assert compute_freshness_lifetime(header, shared=True) == 600
    assert compute_freshness_lifetime(header, shared=False) == 60
    assert _action(header, shared=True, elapsed=100) is CacheAction.STORE_FRESH
    assert _action(header, shared=False, elapsed=100) is CacheAction.REVALIDATE


def test_expires_fallback():
    assert compute_freshness_lifetime(None, shared=False, expires=150, date=100) == 50
    assert compute_freshness_lifetime(None, shared=False, expires=50, date=100) == 0
    assert compute_freshness_lifetime(None, shared=False) == 0
    assert _action(None, expires=1100, elapsed=99) is CacheAction.STORE_FRESH


def test_current_age_formula():
    # apparent = 110 - 90 = 20; corrected = 5 + 10 = 15; resident = 30.
    assert (
        compute_current_age(
            request_time=100, response_time=110, now=140, date=90, age="5"
        )
        == 50
    )
    # corrected = 100 + 10 = 110 exceeds apparent.
    assert (
        compute_current_age(
            request_time=100, response_time=110, now=140, date=90, age=100
        )
        == 140
    )


@pytest.mark.parametrize("age", [-5, "-5", "1.5", "x", "", 2.5, True, None])
def test_malformed_age_header_counts_as_zero(age):
    assert compute_current_age(response_time=10, now=15, age=age) == 5


def test_age_header_list_uses_first_member():
    assert compute_current_age(response_time=10, now=10, age="7, 9") == 7


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"response_time": 10, "now": 9}, ValueError),
        ({"response_time": 10, "now": 11, "request_time": 11}, ValueError),
        ({"response_time": 10, "now": float("nan")}, ValueError),
        ({"response_time": "10", "now": 11}, TypeError),
    ],
)
def test_invalid_times_raise(kwargs, error):
    with pytest.raises(error):
        compute_current_age(**kwargs)


@pytest.mark.parametrize("shared", [True, False])
def test_no_store_takes_precedence(shared):
    header = "no-store, no-cache, max-age=600, stale-while-revalidate=60"
    assert _action(header, shared=shared) is CacheAction.BYPASS
    assert _action("max-age=600", "No-Store", shared=shared) is CacheAction.BYPASS


def test_private_bypasses_only_shared_cache():
    assert _action("private, max-age=60", shared=True) is CacheAction.BYPASS
    assert _action("private, max-age=60") is CacheAction.STORE_FRESH


def test_no_cache_revalidates():
    assert _action("no-cache, max-age=60") is CacheAction.REVALIDATE
    assert _action("max-age=60", "no-cache") is CacheAction.REVALIDATE


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (59, CacheAction.STORE_FRESH),
        (60, CacheAction.SERVE_STALE),
        (89, CacheAction.SERVE_STALE),
        (90, CacheAction.REVALIDATE),
    ],
)
def test_stale_while_revalidate_window(elapsed, expected):
    header = "max-age=60, stale-while-revalidate=30"
    assert _action(header, elapsed=elapsed) is expected


@pytest.mark.parametrize(
    ("header", "shared"),
    [
        ("max-age=60, must-revalidate", False),
        ("max-age=60, proxy-revalidate", True),
        ("s-maxage=60", True),
    ],
)
def test_stale_reuse_can_be_forbidden(header, shared):
    header += ", stale-while-revalidate=30"
    assert _action(header, shared=shared, elapsed=70) is CacheAction.REVALIDATE


def test_request_max_age():
    assert _action("max-age=60", "max-age=10", elapsed=10) is CacheAction.STORE_FRESH
    assert _action("max-age=60", "max-age=10", elapsed=11) is CacheAction.REVALIDATE
    assert _action("max-age=60", "max-age=0") is CacheAction.REVALIDATE
    stale = "max-age=60, stale-while-revalidate=30"
    assert _action(stale, "max-age=100", elapsed=70) is CacheAction.REVALIDATE


def test_immutable_ignores_reload_in_private_cache_while_fresh():
    header = "max-age=60, immutable"
    assert _action(header, "max-age=0") is CacheAction.STORE_FRESH
    assert _action(header, "max-age=0", shared=True) is CacheAction.REVALIDATE
    assert _action(header, "max-age=0", elapsed=60) is CacheAction.REVALIDATE


def test_malformed_headers_do_not_crash_the_decision():
    decision = evaluate_cache(
        "max-age=-10", "max-age=oops", shared=True, response_time=0, now=0
    )
    assert decision.action is CacheAction.REVALIDATE
    assert decision.freshness_lifetime == 0
    assert decision.current_age == 0
