"""Tests for the RFC 9111 Cache-Control parser and decision engine."""

import pytest

from repo_ready.http_cache_validator_m23_d05 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


def test_parses_every_directive_case_insensitively():
    parsed = parse_cache_control(
        "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30,"
        " IMMUTABLE, Private, PUBLIC"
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


@pytest.mark.parametrize("header", [None, "", " , ,", "unknown=1", []])
def test_empty_or_unknown_headers(header):
    assert parse_cache_control(header) == CacheControl()


def test_quoted_values_repeats_and_multiple_lines():
    parsed = parse_cache_control(['max-age="10", ext="a, no-store"', "max-age=99"])
    assert parsed == CacheControl(max_age=10)


def test_unterminated_quote_does_not_hide_later_directives():
    assert parse_cache_control('ext=", no-store').no_store


@pytest.mark.parametrize("value", ["-1", "1.5", "abc", "", '"', '"-3"', "+5", "²"])
@pytest.mark.parametrize("name", ["max-age", "s-maxage", "stale-while-revalidate"])
def test_malformed_values_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}, public")
    assert parsed == CacheControl(public=True, invalid=(name,))


def test_missing_value_and_first_occurrence_wins():
    parsed = parse_cache_control("max-age, max-age=5")
    assert parsed.max_age is None
    assert parsed.invalid == ("max-age",)


def test_huge_value_is_capped():
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == MAX_DELTA_SECONDS


@pytest.mark.parametrize("header", [5, [b"no-store"]])
def test_wrong_header_type(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


def test_s_maxage_overrides_max_age_only_when_shared():
    header = "max-age=10, s-maxage=100"
    assert freshness_lifetime(header, shared=True) == 100
    assert freshness_lifetime(header) == 10
    assert decide_cache_action(header, age=50, shared=True).action == "store_fresh"
    assert decide_cache_action(header, age=50).action == "revalidate"


def test_expires_fallback_and_malformed_max_age_is_stale():
    assert freshness_lifetime(None, expires=1500, date=1000) == 500
    assert freshness_lifetime("max-age=5", expires=1500, date=1000) == 5
    assert freshness_lifetime(None, expires=900, date=1000) == 0
    assert freshness_lifetime("max-age=-1", expires=1500, date=1000) == 0
    assert freshness_lifetime("s-maxage=x, max-age=9", shared=True) == 0
    assert freshness_lifetime("s-maxage=x, max-age=9") == 9
    with pytest.raises(ValueError):
        freshness_lifetime(None, expires=1500)


def test_current_age():
    # apparent = 10, corrected = 5 + 2 = 7, resident = 20
    assert current_age(
        request_time=108, response_time=110, now=130, date=100, age="5"
    ) == 30
    # corrected = 50 + 2 = 52 beats apparent = 10
    assert current_age(
        request_time=108, response_time=110, now=130, date=100, age="50, 9"
    ) == 72


@pytest.mark.parametrize("age", ["-5", "1.5", "junk", -5])
def test_malformed_age_header_is_ignored(age):
    assert current_age(request_time=10, response_time=10, now=15, age=age) == 5


def test_current_age_and_decision_errors():
    with pytest.raises(ValueError):
        current_age(request_time=20, response_time=10, now=30)
    with pytest.raises(ValueError):
        decide_cache_action("max-age=1", age=-1)
    with pytest.raises(ValueError):
        decide_cache_action("max-age=1", age=float("nan"))
    with pytest.raises(TypeError):
        decide_cache_action("max-age=1", age="1")


@pytest.mark.parametrize(
    "response, request_header",
    [
        ("no-store, max-age=100, stale-while-revalidate=50", None),
        ("no-cache, no-store", None),
        ("max-age=100", "no-store, no-cache"),
    ],
)
def test_no_store_takes_precedence(response, request_header):
    assert decide_cache_action(response, request=request_header).action == "bypass"


def test_private_response_in_shared_and_private_caches():
    assert decide_cache_action("private, max-age=9", shared=True).action == "bypass"
    assert decide_cache_action("private, max-age=9").action == "store_fresh"


@pytest.mark.parametrize(
    "age, action",
    [(9, "store_fresh"), (10, "serve_stale"), (14, "serve_stale"), (15, "revalidate")],
)
def test_stale_while_revalidate_window(age, action):
    header = "max-age=10, stale-while-revalidate=5"
    assert decide_cache_action(header, age=age).action == action


@pytest.mark.parametrize(
    "header, shared",
    [
        ("max-age=1, must-revalidate", False),
        ("max-age=1, proxy-revalidate", True),
        ("s-maxage=1", True),
    ],
)
def test_directives_that_forbid_serving_stale(header, shared):
    header += ", stale-while-revalidate=60"
    assert decide_cache_action(header, age=2, shared=shared).action == "revalidate"


def test_request_directives():
    header = "max-age=100"
    assert decide_cache_action(header, request="no-cache").action == "revalidate"
    assert decide_cache_action(header, request="max-age=5", age=5).action == (
        "store_fresh"
    )
    assert decide_cache_action(header, request="max-age=5", age=6).action == (
        "revalidate"
    )
    stale = "max-age=1, stale-while-revalidate=60"
    assert decide_cache_action(stale, request="max-age=50", age=2).action == (
        "revalidate"
    )


def test_immutable_ignores_reload_only_while_fresh_in_private_cache():
    header = "max-age=100, immutable"
    reload = "max-age=0"
    assert decide_cache_action(header, request=reload, age=5).action == "store_fresh"
    assert decide_cache_action(header, request=reload, age=101).action == "revalidate"
    shared = decide_cache_action(header, request=reload, age=5, shared=True)
    assert shared.action == "revalidate"
