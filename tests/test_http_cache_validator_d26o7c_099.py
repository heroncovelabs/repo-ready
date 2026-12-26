"""Tests for the RFC 9111 cache-control decision engine."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d26o7c_099 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
)

# Sun, 06 Nov 1994 08:49:37 GMT
EPOCH = 784111777
DATE = "Sun, 06 Nov 1994 08:49:37 GMT"
LATER = "Sun, 06 Nov 1994 08:51:37 GMT"


def decide(cache_control, *, age=0, shared=False, request=None):
    return decide_cache_action(
        {"Cache-Control": cache_control},
        request,
        shared=shared,
        now=1000 + age,
        response_time=1000,
    )


def test_parse_all_directives_case_insensitively():
    parsed = parse_cache_control(
        "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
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


@pytest.mark.parametrize("value", [None, "", " , ,", []])
def test_parse_empty(value):
    assert parse_cache_control(value) == CacheControl()


def test_parse_multiple_lines_quotes_and_duplicates():
    parsed = parse_cache_control(['max-age="60"', "max-age=10, public"])
    assert (parsed.max_age, parsed.public) == (60, True)
    quoted = parse_cache_control('private="a, no-store", max-age=5')
    assert (quoted.private, quoted.no_store, quoted.max_age) == (True, False, 5)


def test_unterminated_quote_does_not_hide_directives():
    assert parse_cache_control('x="abc, no-store').no_store


@pytest.mark.parametrize(
    "text",
    ["max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age",
     "max-age = 60", 'max-age="', "max-age=+5", "max-age=\u0663"],
)
def test_malformed_age_directive_is_rejected(text):
    parsed = parse_cache_control(text)
    assert parsed.max_age is None
    assert parsed.invalid == ("max-age",)
    assert decide(text).action == "revalidate"


def test_malformed_s_maxage_falls_back_to_max_age():
    headers = {"Cache-Control": "s-maxage=-5, max-age=60"}
    assert compute_freshness_lifetime(headers, shared=True) == 60


def test_malformed_stale_window_is_not_used():
    result = decide("max-age=10, stale-while-revalidate=-1", age=11)
    assert result.action == "revalidate"


def test_huge_values_are_capped():
    assert parse_cache_control("max-age=" + "9" * 6000).max_age == MAX_DELTA_SECONDS


def test_s_maxage_overrides_max_age_for_shared_only():
    headers = {"cache-control": "max-age=10, s-maxage=100"}
    assert compute_freshness_lifetime(headers, shared=True) == 100
    assert compute_freshness_lifetime(headers, shared=False) == 10
    value = "max-age=10, s-maxage=100"
    assert decide(value, age=50, shared=True).action == "store_fresh"
    assert decide(value, age=50).action == "revalidate"


def test_expires_fallback():
    headers = {"Date": DATE, "Expires": LATER}
    assert compute_freshness_lifetime(headers, shared=False) == 120
    assert compute_freshness_lifetime(
        {"Expires": LATER}, shared=False, response_time=EPOCH
    ) == 120
    assert compute_freshness_lifetime({"Expires": "0"}, shared=False) == 0
    assert compute_freshness_lifetime({}, shared=False) == 0


def test_current_age_uses_age_header_and_delay():
    age = compute_current_age(
        {"AGE": "10", "Date": DATE},
        now=EPOCH + 25,
        request_time=EPOCH + 2,
        response_time=EPOCH + 5,
    )
    # max(apparent 5, 10 + delay 3) + resident 20
    assert age == 33


def test_current_age_uses_apparent_age():
    age = compute_current_age(
        {"Date": DATE}, now=EPOCH + 50, response_time=EPOCH + 40
    )
    assert age == 50


@pytest.mark.parametrize("value", ["-5", "1.5", "old", ""])
def test_malformed_age_header_is_ignored(value):
    headers = {"Age": value, "Date": "not a date"}
    assert compute_current_age(headers, now=7, response_time=2) == 5


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("side", ["request", "response"])
def test_no_store_takes_precedence(shared, side):
    value = "public, max-age=60, immutable, no-cache, stale-while-revalidate=60"
    request = None
    if side == "request":
        request = {"Cache-Control": "No-Store"}
    else:
        value += ", no-store"
    assert decide(value, shared=shared, request=request).action == "bypass"


def test_private_and_authorization():
    assert decide("private, max-age=60", shared=True).action == "bypass"
    assert decide("private, max-age=60").action == "store_fresh"
    auth = {"Authorization": "Bearer x"}
    assert decide("max-age=60", shared=True, request=auth).action == "bypass"
    assert decide("max-age=60", request=auth).action == "store_fresh"
    result = decide("public, max-age=60", shared=True, request=auth)
    assert result.action == "store_fresh"


@pytest.mark.parametrize(
    ("age", "action"),
    [(59, "store_fresh"), (60, "serve_stale"), (89, "serve_stale"),
     (90, "revalidate")],
)
def test_stale_while_revalidate_window(age, action):
    result = decide("max-age=60, stale-while-revalidate=30", age=age)
    assert result.action == action
    assert (result.freshness_lifetime, result.current_age) == (60, age)


@pytest.mark.parametrize(
    ("extra", "shared"),
    [("must-revalidate", False), ("proxy-revalidate", True),
     ("s-maxage=10", True), ("no-cache", False)],
)
def test_stale_forbidden(extra, shared):
    value = f"max-age=10, stale-while-revalidate=30, {extra}"
    assert decide(value, age=15, shared=shared).action == "revalidate"


def test_request_directives_force_revalidation():
    for text in ("no-cache", "max-age=5"):
        request = {"cache-control": text}
        result = decide("max-age=60", age=10, request=request)
        assert result.action == "revalidate"
    request = {"cache-control": "max-age=100"}
    value = "max-age=10, stale-while-revalidate=30"
    assert decide(value, age=15, request=request).action == "revalidate"


def test_immutable_ignores_reload_only_while_fresh_and_private():
    reload = {"Cache-Control": "max-age=0"}
    value = "max-age=60, immutable"
    assert decide(value, age=10, request=reload).action == "store_fresh"
    assert decide(value, age=60, request=reload).action == "revalidate"
    shared = decide(value, age=10, shared=True, request=reload)
    assert shared.action == "revalidate"


def test_invalid_arguments():
    with pytest.raises(TypeError):
        parse_cache_control(60)
    with pytest.raises(TypeError):
        compute_freshness_lifetime([], shared=True)
    with pytest.raises(TypeError):
        compute_freshness_lifetime({}, shared=1)
    with pytest.raises(TypeError):
        compute_current_age({}, now="1", response_time=0)
    with pytest.raises(ValueError):
        compute_current_age({}, now=float("nan"), response_time=0)
