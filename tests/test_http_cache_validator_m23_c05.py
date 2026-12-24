import pytest

from repo_ready.http_cache_validator_m23_c05 import (
    BYPASS,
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


def test_parses_all_directives_case_insensitively() -> None:
    cc = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
    )
    assert cc == CacheControl(
        max_age=60,
        s_maxage=120,
        stale_while_revalidate=30,
        no_cache=True,
        no_store=True,
        immutable=True,
        private=True,
        public=True,
    )


def test_empty_or_missing_header() -> None:
    assert parse_cache_control(None) == CacheControl()
    assert parse_cache_control("") == CacheControl()
    assert parse_cache_control(" , ,") == CacheControl()


def test_quoted_values_and_commas_inside_quotes() -> None:
    cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30"')
    assert cc.private is True
    assert cc.max_age == 30
    assert cc.malformed == ()


def test_first_duplicate_wins_and_unknown_ignored() -> None:
    cc = parse_cache_control("max-age=10, x-custom=1, max-age=99")
    assert cc.max_age == 10


def test_large_delta_seconds_capped() -> None:
    assert parse_cache_control("max-age=99999999999999").max_age == 2**31


@pytest.mark.parametrize(
    "header",
    ["max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=١٢"],
)
def test_malformed_age_directives_are_rejected(header: str) -> None:
    cc = parse_cache_control(header)
    assert cc.max_age is None
    assert cc.malformed == ("max-age",)


def test_malformed_directives_reported_together() -> None:
    cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, public")
    assert cc.malformed == ("s-maxage", "stale-while-revalidate")
    assert cc.public is True


def test_parse_age() -> None:
    assert parse_age(" 42 ") == 42
    assert parse_age("-3") is None
    assert parse_age("4.2") is None
    assert parse_age(None) is None


def test_s_maxage_overrides_max_age_for_shared_cache_only() -> None:
    cc = parse_cache_control("max-age=60, s-maxage=300")
    assert freshness_lifetime(cc, shared=True) == 300
    assert freshness_lifetime(cc, shared=False) == 60
    assert decide("max-age=60, s-maxage=300", shared=True, age=120).action == STORE_FRESH
    assert decide("max-age=60, s-maxage=300", shared=False, age=120).action == REVALIDATE


def test_expires_fallback_and_default_lifetime() -> None:
    assert freshness_lifetime(CacheControl(), shared=False, expires=1100, date=1000) == 100
    assert freshness_lifetime(CacheControl(), shared=False, expires=900, date=1000) == 0
    assert freshness_lifetime(CacheControl(), shared=False) == 0


def test_malformed_lifetime_makes_response_stale() -> None:
    decision = decide("max-age=-10", shared=False, age=0, expires=2000, date=1000)
    assert decision.freshness_lifetime == 0
    assert decision.action == REVALIDATE
    assert decide("s-maxage=1.5, max-age=60", shared=True, age=1).action == REVALIDATE
    assert decide("s-maxage=1.5, max-age=60", shared=False, age=1).action == STORE_FRESH


def test_current_age_calculation() -> None:
    # corrected initial age = max(2, 5 + 2) = 7, resident time = 8
    age = current_age(
        date_value=1000, request_time=1000, response_time=1002, now=1010, age_value=5
    )
    assert age == 15
    assert current_age(date_value=1005, request_time=1000, response_time=1000, now=1000) == 0
    assert current_age(date_value=990, request_time=1000, response_time=1000, now=1003) == 13


def test_no_store_takes_precedence() -> None:
    for header in ("no-store, max-age=600, public", "NO-STORE, stale-while-revalidate=60"):
        decision = decide(header, shared=False, age=0)
        assert decision.action == BYPASS
        assert decision.reason == "no-store"
    assert decide("max-age=600", "no-store, no-cache", shared=True, age=0).action == BYPASS


def test_private_response_bypasses_shared_cache_only() -> None:
    assert decide("private, max-age=60", shared=True, age=0).action == BYPASS
    assert decide("private, max-age=60", shared=False, age=0).action == STORE_FRESH


def test_no_cache_requires_revalidation() -> None:
    assert decide("no-cache, max-age=60", shared=False, age=0).action == REVALIDATE
    assert decide("max-age=60", "no-cache", shared=False, age=0).action == REVALIDATE


def test_request_max_age_and_immutable() -> None:
    assert decide("max-age=600", "max-age=0", shared=False, age=10).action == REVALIDATE
    assert decide("max-age=600, immutable", "max-age=0", shared=False, age=10).action == STORE_FRESH
    assert decide("max-age=600", "max-age=oops", shared=False, age=10).action == STORE_FRESH


def test_stale_while_revalidate_window() -> None:
    header = "max-age=60, stale-while-revalidate=30"
    assert decide(header, shared=False, age=59).action == STORE_FRESH
    assert decide(header, shared=False, age=60).action == SERVE_STALE
    assert decide(header, shared=False, age=90).action == SERVE_STALE
    assert decide(header, shared=False, age=91).action == REVALIDATE
    assert decide("max-age=60, stale-while-revalidate=-1", shared=False, age=61).action == REVALIDATE


def test_decision_reports_lifetime_and_age() -> None:
    decision = decide("max-age=60", shared=False, age=5)
    assert (decision.freshness_lifetime, decision.current_age) == (60, 5)


def test_negative_age_argument_rejected() -> None:
    with pytest.raises(ValueError):
        decide("max-age=60", shared=False, age=-1)
