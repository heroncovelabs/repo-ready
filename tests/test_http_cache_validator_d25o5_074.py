import pytest

from repo_ready.http_cache_validator_d25o5_074 import (
    compute_current_age,
    compute_freshness_lifetime,
    evaluate_cache,
    parse_cache_control,
)

DATE = "Thu, 01 Jan 1970 00:01:40 GMT"
EXPIRES = "Thu, 01 Jan 1970 00:02:10 GMT"

def decision(response=None, *, request=None, shared=False, elapsed=0, **headers):
    return evaluate_cache(
        request,
        response,
        shared=shared,
        request_time=100,
        response_time=100,
        now=100 + elapsed,
        **headers,
    )

def test_parser_handles_case_repeated_fields_and_quoted_commas():
    parsed = parse_cache_control(
        (
            'MAX-AGE = "20", S-MaxAge=5, extension="ignored\\", no-store"',
            'STALE-WHILE-REVALIDATE=10, No-Cache="ETag, Date", PRIVATE, PUBLIC, Immutable',
        )
    )
    assert parsed.max_age == 20
    assert parsed.s_maxage == 5
    assert parsed.stale_while_revalidate == 10
    assert parsed.no_cache and parsed.private and parsed.public and parsed.immutable
    assert not parsed.no_store
    assert not parsed.malformed

def test_s_maxage_overrides_max_age_only_for_shared_caches():
    response = "public, max-age=60, s-maxage=10"
    shared = decision(response, shared=True, elapsed=10)
    private = decision(response, elapsed=10)
    assert (shared.action, shared.freshness_lifetime, shared.current_age) == (
        "revalidate",
        10,
        10,
    )
    assert (private.action, private.freshness_lifetime) == ("store_fresh", 60)
    assert decision("max-age=0, s-maxage=10", shared=True).action == "store_fresh"

@pytest.mark.parametrize("shared", [False, True])
def test_no_store_takes_precedence(shared):
    assert decision("max-age=60, PUBLIC, NO-STORE, no-cache", shared=shared).action == "bypass"
    assert decision("max-age=60", request="NO-STORE, no-cache", shared=shared).action == "bypass"

def test_private_prevents_shared_storage_even_if_public_is_also_present():
    response = 'max-age=60, public, private="Set-Cookie"'
    assert decision(response, shared=True).action == "bypass"
    assert decision(response).action == "store_fresh"

def test_immutable_does_not_override_no_cache_or_expiration():
    assert decision("max-age=60, immutable", request="NO-CACHE").action == "revalidate"
    assert decision("max-age=60, immutable, NO-CACHE").action == "revalidate"
    assert decision("max-age=60, immutable", elapsed=60).action == "revalidate"

def test_request_max_age_limits_reuse():
    assert decision("max-age=60", request="MAX-AGE=5", elapsed=5).action == "store_fresh"
    assert decision("max-age=60", request="MAX-AGE=5", elapsed=6).action == "revalidate"

def test_stale_while_revalidate_is_bounded():
    response = "max-age=10, stale-while-revalidate=5"
    assert decision(response, elapsed=9).action == "store_fresh"
    assert decision(response, elapsed=10).action == "serve_stale"
    assert decision(response, elapsed=14).action == "serve_stale"
    assert decision(response, elapsed=15).action == "revalidate"
    assert decision("max-age=10, stale-while-revalidate=0", elapsed=10).action == "revalidate"

@pytest.mark.parametrize("directive", ["must-revalidate", "proxy-revalidate", "s-maxage=10"])
def test_shared_revalidation_requirements_prevent_stale_reuse(directive):
    response = f"max-age=10, stale-while-revalidate=5, {directive}"
    assert decision(response, shared=True, elapsed=10).action == "revalidate"
    expected = "revalidate" if directive == "must-revalidate" else "serve_stale"
    assert decision(response, elapsed=10).action == expected

@pytest.mark.parametrize("argument", ["-1", "1.5", "+3", "three", "", '"-5"', '" 5 "'])
def test_malformed_age_values_are_rejected(argument):
    response = f"max-age={argument}, stale-while-revalidate=30"
    parsed = parse_cache_control(response)
    assert parsed.max_age is None
    assert parsed.invalid_age_directives == {"max-age"}
    assert decision(response, date=DATE, expires=EXPIRES).action == "revalidate"
    assert decision("max-age=60", request=f"max-age={argument}").action == "revalidate"

def test_duplicate_and_missing_age_arguments_are_rejected():
    response = parse_cache_control(("max-age", "max-age=60, s-maxage=10", "s-maxage=10"))
    assert response.max_age is None
    assert response.s_maxage is None
    assert response.invalid_age_directives == {"max-age", "s-maxage"}

def test_invalid_shared_limit_does_not_affect_private_reuse():
    response = "max-age=60, s-maxage=-1"
    assert decision(response, shared=True).action == "revalidate"
    assert decision(response).action == "store_fresh"
    assert decision("max-age=-1, s-maxage=60", shared=True).action == "store_fresh"

def test_invalid_stale_window_does_not_affect_fresh_reuse():
    response = "max-age=10, stale-while-revalidate=NaN"
    assert decision(response, elapsed=9).action == "store_fresh"
    assert decision(response, elapsed=10).action == "revalidate"

def test_unterminated_quoted_value_does_not_allow_fresh_reuse():
    header = 'max-age=60, extension="unterminated'
    assert parse_cache_control(header).malformed
    assert decision(header).action == "bypass"

def test_large_delta_seconds_saturate_without_integer_conversion_errors():
    assert parse_cache_control("max-age=" + "9" * 5000).max_age == 2**31
    assert parse_cache_control("max-age=" + "0" * 5000 + "2").max_age == 2

def test_current_age_accounts_for_upstream_delay_and_resident_time():
    times = {"request_time": 102, "response_time": 105, "now": 112}
    assert compute_current_age(**times, date=DATE, age="20") == 30
    assert compute_current_age(**times, date=DATE, age="1") == 12
    assert compute_current_age(**times, date=DATE, age="-1") == 12

def test_expires_uses_date_or_receipt_time_and_loses_to_max_age():
    assert decision(date=DATE, expires=EXPIRES, elapsed=29).action == "store_fresh"
    assert decision(date=DATE, expires=EXPIRES, elapsed=30).action == "revalidate"
    assert decision(expires=EXPIRES).freshness_lifetime == 30
    assert decision("max-age=10", date=DATE, expires=EXPIRES).freshness_lifetime == 10
    assert compute_freshness_lifetime(parse_cache_control(None), expires="0") == 0
