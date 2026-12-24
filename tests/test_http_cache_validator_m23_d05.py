from repo_ready.http_cache_validator_m23_d05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


def test_parse_case_insensitive():
    cc = parse_cache_control("Max-Age=60, S-MaxAge=120, PUBLIC, Immutable")
    assert (cc.max_age, cc.s_maxage, cc.public, cc.immutable) == (60, 120, True, True)


def test_s_maxage_overrides_for_shared():
    cc = parse_cache_control("max-age=10, s-maxage=100")
    assert freshness_lifetime(cc, shared=True) == 100
    assert freshness_lifetime(cc, shared=False) == 10
    assert decide("max-age=10, s-maxage=100", age=50, shared=True) == STORE_FRESH
    assert decide("max-age=10, s-maxage=100", age=50, shared=False) == REVALIDATE


def test_no_store_precedence():
    assert decide("no-store, max-age=100, public", age=1) == BYPASS
    assert decide("max-age=100", age=1, request_cache_control="no-store") == BYPASS


def test_private_bypasses_shared():
    assert decide("private, max-age=100", age=1, shared=True) == BYPASS
    assert decide("private, max-age=100", age=1, shared=False) == STORE_FRESH


def test_no_cache_revalidates():
    assert decide("no-cache, max-age=100", age=1) == REVALIDATE


def test_stale_while_revalidate():
    h = "max-age=10, stale-while-revalidate=20"
    assert decide(h, age=15) == SERVE_STALE
    assert decide(h, age=31) == REVALIDATE
    assert decide(h, age=5) == STORE_FRESH


def test_malformed_headers():
    for h in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "s-maxage=1.5"):
        cc = parse_cache_control(h)
        assert cc.max_age is None and cc.s_maxage is None
        assert cc.errors
        assert decide(h, age=1) == REVALIDATE
    for h in ("", None):
        assert parse_cache_control(h).errors == ()
    assert parse_cache_control("max-age=5, bogus=x").max_age == 5


def test_current_age():
    assert current_age("10", response_time=100, now=105) == 15
    assert current_age("-3", response_time=100, now=100) == 0
    assert current_age(None, response_time=100, now=100, date_value=90) == 10
