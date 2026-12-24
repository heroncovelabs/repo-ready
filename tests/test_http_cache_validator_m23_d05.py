import pytest

from repo_ready.http_cache_validator_m23_d05 import (
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


def test_parse_all_directives_case_insensitively():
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


def test_parse_quoted_values_multiple_lines_and_duplicates():
    parsed = parse_cache_control(
        ['no-cache="Set-Cookie, no-store", max-age="5"', "max-age=9, x-unknown=1"]
    )
    assert parsed == CacheControl(max_age=5, no_cache=True)


def test_unterminated_quote_does_not_hide_later_directives():
    assert parse_cache_control('x="abc, no-store').no_store


@pytest.mark.parametrize("header", [None, "", " , ,", []])
def test_parse_empty(header):
    assert parse_cache_control(header) == CacheControl()


@pytest.mark.parametrize("header", [5, b"no-store", ["no-store", 1]])
def test_parse_rejects_wrong_type(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


@pytest.mark.parametrize(
    "value", ["-1", "1.5", "abc", "", "+5", "1e3", "\u0665", '"']
)
@pytest.mark.parametrize(
    "name", ["max-age", "s-maxage", "stale-while-revalidate"]
)
def test_malformed_delta_is_rejected_safely(name, value):
    parsed = parse_cache_control(f"{name}={value}, public")
    assert parsed == CacheControl(public=True, invalid=(name,))


def test_missing_argument_and_huge_values():
    assert parse_cache_control("max-age").invalid == ("max-age",)
    assert parse_cache_control("max-age=" + "9" * 6000).max_age == 2**31


def test_malformed_freshness_is_stale():
    decision = decide("max-age=-5, stale-while-revalidate=60")
    assert (decision.action, decision.freshness_lifetime) == ("revalidate", 0)
    shared = decide("s-maxage=x, max-age=100", shared=True)
    assert (shared.action, shared.freshness_lifetime) == ("revalidate", 0)
    assert decide("s-maxage=x, max-age=100").action == "store_fresh"


def test_malformed_request_max_age_is_ignored():
    assert decide("max-age=60", request_header="max-age=-1", age=5).action == (
        "store_fresh"
    )


def test_s_maxage_overrides_max_age_only_when_shared():
    directives = parse_cache_control("max-age=100, s-maxage=10")
    assert freshness_lifetime(directives, shared=True) == 10
    assert freshness_lifetime(directives) == 100
    header = "max-age=100, s-maxage=10, stale-while-revalidate=60"
    assert decide(header, age=20, shared=True).action == "revalidate"
    assert decide(header, age=20).action == "store_fresh"


@pytest.mark.parametrize("shared", [True, False])
def test_no_store_takes_precedence(shared):
    header = "max-age=60, no-cache, private, immutable, no-store"
    assert decide(header, shared=shared).action == "bypass"
    assert decide("max-age=60", request_header="No-Store", shared=shared).action == (
        "bypass"
    )


def test_private_and_public():
    assert decide("private, max-age=60", shared=True).action == "bypass"
    assert decide("private, max-age=60").action == "store_fresh"
    assert decide("public, max-age=60", shared=True).action == "store_fresh"


def test_no_cache_revalidates():
    assert decide("no-cache, max-age=60").action == "revalidate"
    assert decide("max-age=60", request_header="no-cache").action == "revalidate"


@pytest.mark.parametrize(
    "age, action",
    [
        (59, "store_fresh"),
        (60, "serve_stale"),
        (89, "serve_stale"),
        (90, "revalidate"),
    ],
)
def test_stale_while_revalidate_boundaries(age, action):
    assert decide("max-age=60, stale-while-revalidate=30", age=age).action == action


@pytest.mark.parametrize(
    "extra, shared",
    [("must-revalidate", False), ("proxy-revalidate", True)],
)
def test_revalidate_directives_forbid_stale(extra, shared):
    header = f"max-age=60, stale-while-revalidate=30, {extra}"
    assert decide(header, age=70, shared=shared).action == "revalidate"


def test_request_max_age():
    header = "max-age=60, stale-while-revalidate=30"
    assert decide(header, request_header="max-age=10", age=10).action == (
        "store_fresh"
    )
    assert decide(header, request_header="max-age=10", age=11).action == "revalidate"
    assert decide(header, request_header="max-age=100", age=70).action == (
        "revalidate"
    )


def test_immutable_ignores_reload_only_while_fresh_in_private_cache():
    header = "max-age=60, immutable"
    reload = "max-age=0"
    assert decide(header, request_header=reload, age=5).action == "store_fresh"
    assert decide(header, request_header=reload, age=60).action == "revalidate"
    assert decide(header, request_header=reload, age=5, shared=True).action == (
        "revalidate"
    )


def test_current_age():
    # apparent = 102 - 90 = 12; corrected = 5 + 2 = 7; resident = 8
    assert (
        current_age(
            now=110,
            request_time=100,
            response_time=102,
            date_value=90,
            age_value="5",
        )
        == 20
    )
    # corrected = 30 + 2 = 32 exceeds apparent = 12
    assert (
        current_age(
            now=110,
            request_time=100,
            response_time=102,
            date_value=90,
            age_value=30,
        )
        == 40
    )
    assert current_age(now=15, response_time=10, date_value=50) == 5


@pytest.mark.parametrize("value", [None, "-3", "2.5", "x", -1, True])
def test_malformed_age_header_is_ignored(value):
    assert parse_age(value) is None
    assert current_age(now=12, response_time=10, age_value=value) == 2


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"now": 1, "response_time": 2}, ValueError),
        ({"now": 3, "response_time": 2, "request_time": 3}, ValueError),
        ({"now": float("nan"), "response_time": 2}, ValueError),
        ({"now": "3", "response_time": 2}, TypeError),
    ],
)
def test_current_age_errors(kwargs, error):
    with pytest.raises(error):
        current_age(**kwargs)


@pytest.mark.parametrize(
    "age, error",
    [(-1, ValueError), (float("inf"), ValueError), (None, TypeError)],
)
def test_decide_rejects_bad_age(age, error):
    with pytest.raises(error):
        decide("max-age=60", age=age)
