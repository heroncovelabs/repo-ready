from __future__ import annotations

import pytest

from repo_ready.http_cache_validator_d26o7a_099 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


def test_parse_directives_case_insensitive():
    cc = parse_cache_control("MAX-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Immutable, Private, Public, Must-Revalidate")
    assert cc.max_age == 60
    assert cc.s_maxage == 120
    assert cc.no_cache and cc.no_store and cc.immutable
    assert cc.private and cc.public and cc.must_revalidate


def test_parse_stale_while_revalidate_and_quoted_value():
    cc = parse_cache_control('max-age="30", stale-while-revalidate=10')
    assert cc.max_age == 30
    assert cc.stale_while_revalidate == 10


def test_parse_empty_and_none_inputs():
    assert parse_cache_control(None) == CacheControl()
    assert parse_cache_control("") == CacheControl()
    assert parse_cache_control("   ") == CacheControl()
    assert parse_cache_control(42) == CacheControl()  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["-1", "1.5", "+5", "abc", "", "1e3", "0x10", "5 s"])
def test_malformed_max_age_is_ignored(value):
    cc = parse_cache_control(f"max-age={value}")
    assert cc.max_age is None


def test_max_age_without_value_is_ignored():
    assert parse_cache_control("max-age").max_age is None


def test_conflicting_duplicate_max_age_is_ignored():
    assert parse_cache_control("max-age=10, max-age=20").max_age is None


def test_identical_duplicate_max_age_is_kept():
    assert parse_cache_control("max-age=10, max-age=10").max_age == 10


def test_malformed_s_maxage_and_swr_are_ignored_without_crash():
    cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x")
    assert cc.s_maxage is None
    assert cc.stale_while_revalidate is None


@pytest.mark.parametrize("value", ["-1", "1.0", "abc", "", None])
def test_parse_age_header_rejects_malformed(value):
    assert parse_age_header(value) is None


def test_parse_age_header_valid():
    assert parse_age_header("42") == 42
    assert parse_age_header(" 7 ") == 7


def test_current_age_uses_larger_of_apparent_and_header():
    assert current_age("100", date_epoch=1000, now_epoch=1030) == 100
    assert current_age("10", date_epoch=1000, now_epoch=1030) == 30


def test_current_age_malformed_header_ignored():
    assert current_age("-3", date_epoch=1000, now_epoch=1005) == 5
    assert current_age("oops") == 0


def test_current_age_never_negative():
    assert current_age(None, date_epoch=2000, now_epoch=1000) == 0


def test_freshness_s_maxage_overrides_max_age_for_shared_only():
    cc = parse_cache_control("max-age=60, s-maxage=300")
    assert freshness_lifetime(cc, shared=True) == 300
    assert freshness_lifetime(cc, shared=False) == 60


def test_freshness_zero_when_no_lifetime():
    assert freshness_lifetime(CacheControl(), shared=True) == 0


def test_store_fresh_within_lifetime():
    cc = parse_cache_control("max-age=60")
    assert decide_action(cc, age=10, shared=False) == ACTION_STORE_FRESH


def test_revalidate_when_expired_without_swr():
    cc = parse_cache_control("max-age=60")
    assert decide_action(cc, age=60, shared=False) == ACTION_REVALIDATE


def test_s_maxage_override_changes_decision_for_shared_cache():
    cc = parse_cache_control("max-age=10, s-maxage=100")
    assert decide_action(cc, age=50, shared=True) == ACTION_STORE_FRESH
    assert decide_action(cc, age=50, shared=False) == ACTION_REVALIDATE


def test_no_store_takes_precedence_over_no_cache_and_fresh():
    cc = parse_cache_control("max-age=60, no-store, no-cache")
    assert decide_action(cc, age=0, shared=False) == ACTION_BYPASS


def test_request_no_store_bypasses_fresh_response():
    resp = parse_cache_control("max-age=60")
    req = parse_cache_control("no-store")
    assert decide_action(resp, age=0, shared=False, request=req) == ACTION_BYPASS


def test_no_cache_forces_revalidate_even_when_fresh():
    resp = parse_cache_control("max-age=60, no-cache")
    assert decide_action(resp, age=1, shared=False) == ACTION_REVALIDATE


def test_request_no_cache_forces_revalidate():
    resp = parse_cache_control("max-age=60")
    req = parse_cache_control("no-cache")
    assert decide_action(resp, age=1, shared=False, request=req) == ACTION_REVALIDATE


def test_private_response_bypassed_by_shared_cache_only():
    cc = parse_cache_control("max-age=60, private")
    assert decide_action(cc, age=1, shared=True) == ACTION_BYPASS
    assert decide_action(cc, age=1, shared=False) == ACTION_STORE_FRESH


def test_stale_while_revalidate_serves_stale_inside_window():
    cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
    assert decide_action(cc, age=60, shared=False) == ACTION_SERVE_STALE
    assert decide_action(cc, age=89, shared=False) == ACTION_SERVE_STALE


def test_stale_while_revalidate_window_expires():
    cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
    assert decide_action(cc, age=90, shared=False) == ACTION_REVALIDATE


def test_malformed_swr_does_not_allow_serve_stale():
    cc = parse_cache_control("max-age=60, stale-while-revalidate=-30")
    assert decide_action(cc, age=61, shared=False) == ACTION_REVALIDATE


def test_request_max_age_caps_acceptable_age():
    resp = parse_cache_control("max-age=600")
    req = parse_cache_control("max-age=5")
    assert decide_action(resp, age=10, shared=False, request=req) == ACTION_REVALIDATE
    assert decide_action(resp, age=3, shared=False, request=req) == ACTION_STORE_FRESH


def test_negative_age_is_clamped_to_zero():
    cc = parse_cache_control("max-age=60")
    assert decide_action(cc, age=-5, shared=False) == ACTION_STORE_FRESH


def test_immutable_parsed_without_changing_freshness():
    cc = parse_cache_control("immutable")
    assert cc.immutable
    assert decide_action(cc, age=0, shared=False) == ACTION_REVALIDATE
