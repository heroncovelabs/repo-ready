"""Tests for the RFC 9111 Cache-Control parser and decision engine."""

import pytest

from repo_ready.http_cache_validator_d25o1_055 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def test_parses_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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


def test_quoted_values_multiple_lines_and_first_occurrence():
    parsed = parse_cache_control(['max-age="60", private="a, no-store"', "max-age=5"])
    assert parsed.max_age == 60
    assert parsed.private
    assert not parsed.no_store


def test_unterminated_quote_does_not_hide_no_store():
    assert parse_cache_control('x="abc, no-store').no_store


@pytest.mark.parametrize("header", [None, "", " , ,", "unknown=1, =5", []])
def test_empty_or_unknown_input(header):
    assert parse_cache_control(header) == CacheControl()


@pytest.mark.parametrize("header", [5, b"max-age=1", ["max-age=1", None]])
def test_wrong_header_type(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


@pytest.mark.parametrize(
    "value", ["-1", "1.5", "abc", "", "+3", "1 0", "\u0663", '"-2"']
)
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_values_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}, public")
    assert parsed == CacheControl(public=True, rejected=(name,))


def test_missing_value_and_later_duplicate_stay_rejected():
    parsed = parse_cache_control("max-age, max-age=60")
    assert parsed.max_age is None
    assert parsed.rejected == ("max-age",)


def test_huge_values_are_capped():
    assert parse_delta_seconds("9" * 10000) == MAX_DELTA_SECONDS
    assert parse_delta_seconds("0" * 20 + "7") == 7


def test_s_maxage_overrides_only_in_shared_cache():
    parsed = parse_cache_control("max-age=10, s-maxage=100")
    assert freshness_lifetime(parsed, shared=True) == 100
    assert freshness_lifetime(parsed, shared=False) == 10
    header = "max-age=10, s-maxage=100"
    assert decide(header, shared=True, age=50).action is CacheAction.STORE_FRESH
    assert decide(header, shared=False, age=50).action is CacheAction.REVALIDATE


def test_expires_fallback():
    empty = CacheControl()
    assert freshness_lifetime(empty, shared=False, expires=150, date=100) == 50
    assert freshness_lifetime(empty, shared=False, expires=50, date=100) == 0
    assert freshness_lifetime(empty, shared=False) == 0
    with pytest.raises(ValueError):
        freshness_lifetime(empty, shared=False, expires=150)


def test_rejected_freshness_directive_is_stale():
    bad_shared = parse_cache_control("s-maxage=-1, max-age=60")
    assert freshness_lifetime(bad_shared, shared=True) == 0
    assert freshness_lifetime(bad_shared, shared=False) == 60
    bad = parse_cache_control("max-age=x")
    assert freshness_lifetime(bad, shared=False, expires=200, date=100) == 0
    decision = decide("max-age=-5, stale-while-revalidate=60", shared=False, age=0)
    assert decision.action is CacheAction.REVALIDATE


def test_current_age():
    age = current_age(
        request_time=100, response_time=102, now=110, date=90, age="5, 99"
    )
    assert age == 20  # max(apparent 12, corrected 5 + 2) + resident 8


@pytest.mark.parametrize("header", [None, "-5", "1.5", "junk", -5])
def test_current_age_ignores_bad_age_header(header):
    assert current_age(request_time=10, response_time=12, now=15, age=header) == 5


def test_current_age_errors():
    with pytest.raises(ValueError):
        current_age(request_time=-1, response_time=0, now=0)
    with pytest.raises(ValueError):
        current_age(request_time=0, response_time=0, now=float("nan"))
    with pytest.raises(TypeError):
        current_age(request_time=0, response_time=0, now="1")
    with pytest.raises(TypeError):
        current_age(request_time=0, response_time=0, now=0, age=1.5)


@pytest.mark.parametrize(
    ("response", "request_header"),
    [
        ("no-store, max-age=60, public, immutable", None),
        ("max-age=60", "no-store"),
        ("no-store, no-cache, stale-while-revalidate=60", "no-cache"),
    ],
)
@pytest.mark.parametrize("shared", [True, False])
def test_no_store_takes_precedence(response, request_header, shared):
    decision = decide(response, request_header, shared=shared, age=0)
    assert decision.action is CacheAction.BYPASS


def test_private_depends_on_cache_type():
    header = "private, max-age=60"
    assert decide(header, shared=True, age=0).action is CacheAction.BYPASS
    assert decide(header, shared=False, age=0).action is CacheAction.STORE_FRESH


@pytest.mark.parametrize(
    ("response", "request_header"),
    [("no-cache, max-age=60", None), ("max-age=60", "no-cache")],
)
def test_no_cache_revalidates(response, request_header):
    decision = decide(response, request_header, shared=False, age=0)
    assert decision.action is CacheAction.REVALIDATE


@pytest.mark.parametrize(
    ("age", "action"),
    [
        (9, CacheAction.STORE_FRESH),
        (10, CacheAction.SERVE_STALE),
        (39, CacheAction.SERVE_STALE),
        (40, CacheAction.REVALIDATE),
    ],
)
def test_stale_while_revalidate_window(age, action):
    header = "max-age=10, stale-while-revalidate=30"
    assert decide(header, shared=False, age=age).action is action


@pytest.mark.parametrize(
    ("extra", "shared"),
    [
        ("must-revalidate", False),
        ("proxy-revalidate", True),
        ("s-maxage=10", True),
    ],
)
def test_directives_that_forbid_stale(extra, shared):
    header = f"max-age=10, stale-while-revalidate=30, {extra}"
    assert decide(header, shared=shared, age=20).action is CacheAction.REVALIDATE


def test_request_max_age_and_immutable_reload():
    plain = decide("max-age=100", "max-age=10", shared=False, age=20)
    assert plain.action is CacheAction.REVALIDATE
    reload = decide("max-age=100, immutable", "max-age=0", shared=False, age=20)
    assert reload.action is CacheAction.STORE_FRESH
    stale = decide("max-age=10, immutable", "max-age=0", shared=False, age=20)
    assert stale.action is CacheAction.REVALIDATE


def test_decision_reports_inputs_and_validates_age():
    decision = decide("max-age=60", shared=False, age=5)
    assert (decision.freshness_lifetime, decision.current_age) == (60, 5)
    with pytest.raises(ValueError):
        decide("max-age=60", shared=False, age=-1)
