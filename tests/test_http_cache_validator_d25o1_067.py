from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d25o1_067 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

DATE = "Thu, 01 Jan 2026 00:00:00 GMT"
LATER = "Thu, 01 Jan 2026 00:02:00 GMT"


def test_parses_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
        "IMMUTABLE, Private, PUBLIC"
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


def test_parses_lines_quotes_duplicates_and_unknown():
    parsed = parse_cache_control(['max-age="5", ext="a, no-store"', "max-age=9, public"])
    assert parsed == CacheControl(max_age=5, public=True)


def test_unterminated_quote_does_not_hide_later_directives():
    parsed = parse_cache_control('max-age="60, no-store')
    assert parsed.no_store
    assert parsed.invalid == ("max-age",)


@pytest.mark.parametrize("header", [None, "", " , ,"])
def test_empty_header(header):
    assert parse_cache_control(header) == CacheControl()


@pytest.mark.parametrize("header", [5, [b"no-store"]])
def test_non_string_header_raises(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


@pytest.mark.parametrize("bad", ["-1", "1.5", "abc", "", "+3", "1e3", "\u0663"])
def test_malformed_delta_seconds_are_rejected(bad):
    parsed = parse_cache_control(
        f"max-age={bad}, s-maxage={bad}, stale-while-revalidate={bad}"
    )
    assert parsed.max_age is None
    assert parsed.s_maxage is None
    assert parsed.stale_while_revalidate is None
    assert parsed.invalid == ("max-age", "s-maxage", "stale-while-revalidate")
    assert decide(parsed).action == REVALIDATE


def test_missing_value_and_huge_value():
    assert parse_cache_control("max-age").invalid == ("max-age",)
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == MAX_DELTA_SECONDS


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("7", 7), ("7, 9", 7), (0, 0), (-1, None), ("-1", None), ("2.5", None)],
)
def test_parse_age(value, expected):
    assert parse_age(value) == expected


def test_parse_age_bad_type():
    with pytest.raises(TypeError):
        parse_age(1.5)


def test_current_age_formula():
    # apparent 102-100=2; corrected 10+(102-101)=11; resident 120-102=18
    age = current_age(
        now=120, response_time=102, request_time=101, date_value=100, age_header="10"
    )
    assert age == 29


def test_current_age_apparent_age_dominates_and_bad_age_ignored():
    assert current_age(now=60, response_time=50, date_value=20, age_header="-5") == 40


def test_current_age_clamps_skew():
    assert current_age(now=5, response_time=10, request_time=20, date_value=30) == 0


@pytest.mark.parametrize(("now", "error"), [("1", TypeError), (float("nan"), ValueError)])
def test_current_age_invalid_time(now, error):
    with pytest.raises(error):
        current_age(now=now, response_time=0)


def test_s_maxage_overrides_only_in_shared_cache():
    header = "max-age=10, s-maxage=100"
    assert freshness_lifetime(header, shared=True) == 100
    assert freshness_lifetime(header, shared=False) == 10
    assert decide(header, age=50, shared=True).action == STORE_FRESH
    assert decide(header, age=50).action == REVALIDATE


def test_expires_fallback_and_precedence():
    assert freshness_lifetime(None, expires=LATER, date=DATE) == 120
    assert freshness_lifetime("max-age=5", expires=LATER, date=DATE) == 5
    assert freshness_lifetime(None, expires="0", date=DATE) == 0
    assert freshness_lifetime(None, expires=DATE, date=LATER) == 0
    assert freshness_lifetime("max-age=-1", expires=LATER, date=DATE) == 0


def test_invalid_s_maxage_is_stale_for_shared_only():
    header = "s-maxage=x, max-age=60"
    assert freshness_lifetime(header, shared=True) == 0
    assert freshness_lifetime(header) == 60


@pytest.mark.parametrize(
    ("response", "request_header"),
    [("no-store, max-age=60, immutable", None), ("max-age=60", "No-Store"),
     ("no-cache, no-store", "no-cache")],
)
def test_no_store_takes_precedence(response, request_header):
    assert decide(response, request_header).action == BYPASS


def test_private_bypasses_shared_cache_only():
    assert decide("private, max-age=60", shared=True).action == BYPASS
    assert decide("private, max-age=60").action == STORE_FRESH


@pytest.mark.parametrize(
    ("response", "request_header"),
    [("no-cache, max-age=60", None), ("max-age=60, immutable", "no-cache")],
)
def test_no_cache_revalidates(response, request_header):
    assert decide(response, request_header).action == REVALIDATE


@pytest.mark.parametrize(
    ("age", "action"),
    [(59, STORE_FRESH), (60, SERVE_STALE), (89, SERVE_STALE), (90, REVALIDATE)],
)
def test_stale_while_revalidate_window(age, action):
    decision = decide("max-age=60, stale-while-revalidate=30", age=age)
    assert decision.action == action
    assert decision.freshness_lifetime == 60
    assert decision.current_age == age


@pytest.mark.parametrize(
    ("directive", "shared"),
    [("must-revalidate", False), ("proxy-revalidate", True), ("s-maxage=10", True)],
)
def test_directives_forbidding_stale(directive, shared):
    header = f"max-age=10, stale-while-revalidate=30, {directive}"
    assert decide(header, age=15, shared=shared).action == REVALIDATE


def test_request_max_age():
    response = "max-age=60, stale-while-revalidate=30"
    assert decide(response, "max-age=10", age=10).action == STORE_FRESH
    assert decide(response, "max-age=10", age=11).action == REVALIDATE
    assert decide(response, "max-age=100", age=70).action == REVALIDATE
    assert decide(response, "max-age=-1", age=11).action == STORE_FRESH


@pytest.mark.parametrize(("age", "error"), [(-1, ValueError), (None, TypeError)])
def test_decide_invalid_age(age, error):
    with pytest.raises(error):
        decide("max-age=60", age=age)
