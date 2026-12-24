"""Tests for the RFC 9111 Cache-Control parser and decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d24e1_041 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)

# Sun, 06 Nov 1994 08:49:37 GMT as epoch seconds.
EPOCH = 784111777
DATE = "Sun, 06 Nov 1994 08:49:37 GMT"
LATER = "Sun, 06 Nov 1994 08:51:37 GMT"


def _decide(cache_control, *, age=0, shared=False, request=None):
    return decide(
        {"Cache-Control": cache_control},
        shared=shared,
        request_time=EPOCH,
        response_time=EPOCH,
        now=EPOCH + age,
        request_headers=request,
    )


def test_parses_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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


@pytest.mark.parametrize("header", [None, "", " , ,", "unknown=1"])
def test_empty_or_unknown_headers(header):
    assert parse_cache_control(header) == CacheControl()


def test_repeated_lines_duplicates_and_quoting():
    assert parse_cache_control(["max-age=1", "max-age=9"]).max_age == 1
    assert not parse_cache_control('ext="a, no-store"').no_store
    assert parse_cache_control('max-age="5, no-store').no_store
    assert parse_cache_control('private="Set-Cookie, X-A"').private


@pytest.mark.parametrize(
    "value", ["-1", "1.5", "abc", "", "+5", "1 0", '"5', "\u0665"]
)
@pytest.mark.parametrize(
    "name", ["max-age", "s-maxage", "stale-while-revalidate"]
)
def test_malformed_seconds_are_rejected(name, value):
    parsed = parse_cache_control(f"{name}={value}")
    assert parsed == CacheControl(invalid=(name,))


def test_huge_values_are_capped():
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == MAX_DELTA_SECONDS
    assert parse_cache_control("max-age=0007").max_age == 7


@pytest.mark.parametrize("header", [5, b"no-store", [1]])
def test_wrong_header_type(header):
    with pytest.raises(TypeError):
        parse_cache_control(header)


def test_s_maxage_overrides_max_age_only_when_shared():
    headers = {"cache-control": "max-age=10, s-maxage=100"}
    assert freshness_lifetime(headers, shared=True) == 100
    assert freshness_lifetime(headers, shared=False) == 10
    header = "max-age=10, s-maxage=100"
    assert _decide(header, age=50, shared=True).action == "store_fresh"
    assert _decide(header, age=50).action == "revalidate"


def test_expires_lifetime_and_fallbacks():
    headers = {"Date": DATE, "Expires": LATER}
    assert freshness_lifetime(headers, shared=False) == 120
    assert freshness_lifetime(
        {"Expires": LATER}, shared=False, response_time=EPOCH
    ) == 120
    assert freshness_lifetime({"Expires": LATER}, shared=False) == 0
    assert freshness_lifetime({"Date": DATE, "Expires": "0"}, shared=False) == 0
    assert freshness_lifetime({}, shared=True) == 0


def test_malformed_governing_directive_means_stale():
    headers = {"Cache-Control": "max-age=-5", "Date": DATE, "Expires": LATER}
    assert freshness_lifetime(headers, shared=False) == 0
    shared = {"Cache-Control": "s-maxage=x, max-age=60"}
    assert freshness_lifetime(shared, shared=True) == 0
    assert freshness_lifetime(shared, shared=False) == 60
    assert _decide("max-age=1.5").action == "revalidate"


def test_current_age():
    age = current_age(
        {"Age": "10", "Date": DATE},
        request_time=EPOCH,
        response_time=EPOCH + 2,
        now=EPOCH + 7,
    )
    assert age == 17  # corrected age 12 plus 5 resident
    apparent = current_age(
        {"date": DATE},
        request_time=EPOCH + 100,
        response_time=EPOCH + 100,
        now=EPOCH + 100,
    )
    assert apparent == 100


@pytest.mark.parametrize("value", ["-3", "2.5", "old"])
def test_malformed_age_header_is_ignored(value):
    age = current_age(
        {"Age": value}, request_time=EPOCH, response_time=EPOCH, now=EPOCH + 4
    )
    assert age == 4


@pytest.mark.parametrize(
    "now, error",
    [("1", TypeError), (True, TypeError), (float("nan"), ValueError)],
)
def test_invalid_timestamps(now, error):
    with pytest.raises(error):
        current_age({}, request_time=0, response_time=0, now=now)


def test_headers_must_be_a_mapping():
    with pytest.raises(TypeError):
        freshness_lifetime("max-age=1", shared=False)


@pytest.mark.parametrize("shared", [True, False])
def test_no_store_takes_precedence(shared):
    header = "public, immutable, max-age=60, no-cache, no-store"
    assert _decide(header, shared=shared).action == "bypass"
    request = {"Cache-Control": "no-store"}
    assert _decide("max-age=60", shared=shared, request=request).action == "bypass"


def test_private_and_authorization_in_shared_cache():
    assert _decide("private, max-age=60", shared=True).action == "bypass"
    assert _decide("private, max-age=60").action == "store_fresh"
    auth = {"Authorization": "Bearer x"}
    assert _decide("max-age=60", shared=True, request=auth).action == "bypass"
    allowed = _decide("public, max-age=60", shared=True, request=auth)
    assert allowed.action == "store_fresh"


@pytest.mark.parametrize(
    "age, action",
    [
        (59, "store_fresh"),
        (60, "serve_stale"),
        (89, "serve_stale"),
        (90, "revalidate"),
    ],
)
def test_stale_while_revalidate_window(age, action):
    decision = _decide("max-age=60, stale-while-revalidate=30", age=age)
    assert decision.action == action
    assert decision.freshness_lifetime == 60
    assert decision.current_age == age


@pytest.mark.parametrize(
    "extra, shared",
    [("must-revalidate", False), ("proxy-revalidate", True), ("s-maxage=60", True)],
)
def test_directives_that_forbid_stale(extra, shared):
    header = f"max-age=60, stale-while-revalidate=30, {extra}"
    assert _decide(header, age=70, shared=shared).action == "revalidate"


def test_malformed_stale_window_is_ignored():
    header = "max-age=60, stale-while-revalidate=-30"
    assert _decide(header, age=70).action == "revalidate"


def test_request_directives():
    header = "max-age=60, stale-while-revalidate=30"
    no_cache = {"cache-control": "no-cache"}
    assert _decide(header, request=no_cache).action == "revalidate"
    max_age = {"cache-control": "max-age=10"}
    assert _decide(header, age=10, request=max_age).action == "store_fresh"
    assert _decide(header, age=11, request=max_age).action == "revalidate"
    lenient = {"cache-control": "max-age=100"}
    assert _decide(header, age=70, request=lenient).action == "revalidate"
    bad = {"cache-control": "max-age=-1"}
    assert _decide(header, age=10, request=bad).action == "store_fresh"
    assert _decide("no-cache, max-age=60").action == "revalidate"


def test_immutable_survives_reload_but_not_forced_reload():
    reload = {"Cache-Control": "max-age=0"}
    header = "max-age=60, immutable"
    assert _decide(header, age=5, request=reload).action == "store_fresh"
    assert _decide("max-age=60", age=5, request=reload).action == "revalidate"
    assert _decide(header, age=61, request=reload).action == "revalidate"
    forced = {"Cache-Control": "no-cache"}
    assert _decide(header, age=5, request=forced).action == "revalidate"
