from repo_ready.http_cache_validator_d27o10c_197 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def _decide(
    response: str | None,
    *,
    request: str | None = None,
    shared: bool = True,
    age: str | None = None,
    elapsed: float = 0,
):
    return decide(
        request_cache_control=request,
        response_cache_control=response,
        shared=shared,
        stored_at=1000.0,
        now=1000.0 + elapsed,
        age_header=age,
    )


# C1: parsing, case-insensitive names and values.


def test_parse_directive_names_are_case_insensitive():
    cc = parse_cache_control("Max-Age=60, NO-CACHE, S-MAXAGE=30, Private")
    assert cc.max_age.seconds == 60
    assert cc.s_maxage.seconds == 30
    assert cc.no_cache
    assert cc.private
    assert not cc.public


def test_parse_all_listed_directives():
    cc = parse_cache_control(
        "no-store, no-cache, private, public, immutable, must-revalidate, "
        "max-age=1, s-maxage=2, stale-while-revalidate=3"
    )
    assert cc.no_store
    assert cc.no_cache
    assert cc.private
    assert cc.public
    assert cc.immutable
    assert cc.must_revalidate
    assert cc.max_age.seconds == 1
    assert cc.s_maxage.seconds == 2
    assert cc.stale_while_revalidate.seconds == 3


def test_parse_quoted_delta_seconds_and_unknown_directives():
    cc = parse_cache_control('max-age="120", x-custom')
    assert cc.max_age.seconds == 120
    assert cc.unknown == ("x-custom",)


def test_parse_empty_and_none_headers():
    assert parse_cache_control(None) == parse_cache_control("")
    assert parse_cache_control(None).max_age is None
    assert parse_cache_control(" , ,").max_age is None


def test_parse_quoted_field_list_does_not_split_on_comma():
    cc = parse_cache_control('no-cache="Set-Cookie, Age", max-age=5')
    assert cc.no_cache
    assert cc.max_age.seconds == 5


# C2: freshness lifetime and actions for shared vs private caches.


def test_freshness_lifetime_uses_max_age_for_private_cache():
    cc = parse_cache_control("max-age=100")
    assert freshness_lifetime(cc, shared=False) == 100
    assert freshness_lifetime(cc, shared=True) == 100


def test_fresh_response_is_stored_in_both_cache_types():
    assert _decide("max-age=60", shared=True, elapsed=59).action == STORE_FRESH
    assert _decide("max-age=60", shared=False, elapsed=59).action == STORE_FRESH


def test_expired_response_without_swr_revalidates():
    decision = _decide("max-age=60", elapsed=61)
    assert decision.action == REVALIDATE
    assert decision.current_age == 61
    assert decision.freshness_lifetime == 60


def test_no_freshness_info_means_revalidate():
    assert _decide("public").action == REVALIDATE


def test_current_age_includes_age_header_and_resident_time():
    assert current_age("10", stored_at=0, now=5) == 15
    assert current_age(None, stored_at=0, now=7) == 7


def test_request_max_age_caps_acceptable_age():
    decision = _decide("max-age=100", request="max-age=10", elapsed=20)
    assert decision.action == REVALIDATE
    assert decision.reason == "request-max-age-exceeded"


def test_private_response_is_bypassed_by_shared_cache_only():
    assert _decide("private, max-age=60", shared=True).action == BYPASS
    assert _decide("private, max-age=60", shared=False).action == STORE_FRESH


def test_age_header_counts_toward_expiry():
    assert _decide("max-age=60", age="59", elapsed=0).action == STORE_FRESH
    assert _decide("max-age=60", age="60", elapsed=0).action == REVALIDATE


# Requirement: s-maxage override.


def test_s_maxage_overrides_max_age_in_shared_cache():
    # max-age=10 alone would be stale at age 20; s-maxage=100 keeps it fresh.
    decision = _decide("max-age=10, s-maxage=100", shared=True, elapsed=20)
    assert decision.action == STORE_FRESH
    assert decision.freshness_lifetime == 100


def test_s_maxage_is_ignored_by_private_cache():
    decision = _decide("max-age=10, s-maxage=100", shared=False, elapsed=20)
    assert decision.action == REVALIDATE
    assert decision.freshness_lifetime == 10


def test_s_maxage_can_shorten_lifetime_in_shared_cache():
    decision = _decide("max-age=100, s-maxage=5", shared=True, elapsed=6)
    assert decision.action == REVALIDATE
    assert decision.freshness_lifetime == 5


# Requirement: no-store precedence.


def test_response_no_store_bypasses_even_when_fresh():
    decision = _decide("no-store, max-age=600", shared=False, elapsed=0)
    assert decision.action == BYPASS
    assert decision.reason == "no-store"


def test_request_no_store_bypasses_even_when_response_fresh():
    decision = _decide("max-age=600", request="no-store", shared=False)
    assert decision.action == BYPASS


def test_no_store_beats_no_cache_and_swr():
    decision = _decide(
        "no-store, no-cache, max-age=1, stale-while-revalidate=100", elapsed=5
    )
    assert decision.action == BYPASS


def test_no_store_beats_s_maxage_override():
    decision = _decide("no-store, max-age=1, s-maxage=600", shared=True, elapsed=5)
    assert decision.action == BYPASS


# Requirement: stale-while-revalidate.


def test_swr_serves_stale_inside_window():
    decision = _decide("max-age=60, stale-while-revalidate=30", elapsed=70)
    assert decision.action == SERVE_STALE
    assert decision.reason == "stale-while-revalidate"


def test_swr_revalidates_after_window_closes():
    decision = _decide("max-age=60, stale-while-revalidate=30", elapsed=90)
    assert decision.action == REVALIDATE


def test_swr_window_boundary_is_exclusive():
    # Stale by 30 seconds with a 30 second window: no longer serveable.
    decision = _decide("max-age=60, stale-while-revalidate=30", elapsed=90)
    assert decision.action == REVALIDATE
    decision = _decide("max-age=60, stale-while-revalidate=30", elapsed=89)
    assert decision.action == SERVE_STALE


def test_must_revalidate_disables_swr():
    decision = _decide(
        "max-age=60, stale-while-revalidate=30, must-revalidate", elapsed=70
    )
    assert decision.action == REVALIDATE


def test_no_cache_disables_swr():
    decision = _decide("no-cache, max-age=60, stale-while-revalidate=30", elapsed=70)
    assert decision.action == REVALIDATE


def test_immutable_is_parsed_and_does_not_change_decision():
    assert parse_cache_control("max-age=60, immutable").immutable
    assert _decide("max-age=60, immutable", elapsed=1).action == STORE_FRESH


# C3 and C4: malformed headers.


def test_delta_seconds_accepts_digits_and_quoted_digits_only():
    assert parse_delta_seconds("0") == 0
    assert parse_delta_seconds("42") == 42
    assert parse_delta_seconds('"42"') == 42


def test_delta_seconds_rejects_negative_values():
    assert parse_delta_seconds("-1") is None
    assert parse_delta_seconds('"-1"') is None


def test_delta_seconds_rejects_non_digit_values():
    for raw in ["+5", "1.5", "1e3", "abc", "", "  ", "0x10", "١٢", '"5', '5"', None]:
        assert parse_delta_seconds(raw) is None, raw


def test_malformed_max_age_gives_zero_lifetime_and_no_crash():
    for header in ["max-age=-5", "max-age=abc", "max-age", "max-age=", 'max-age="x"']:
        decision = _decide(header, elapsed=0)
        assert decision.action == REVALIDATE, header
        assert decision.freshness_lifetime == 0, header


def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache():
    decision = _decide("max-age=600, s-maxage=-1", shared=True, elapsed=1)
    assert decision.action == REVALIDATE
    assert decision.freshness_lifetime == 0


def test_malformed_s_maxage_is_ignored_by_private_cache():
    decision = _decide("max-age=600, s-maxage=-1", shared=False, elapsed=1)
    assert decision.action == STORE_FRESH
    assert decision.freshness_lifetime == 600


def test_malformed_s_maxage_stale_counts_as_stale_not_fresh():
    decision = _decide("max-age=600, s-maxage=junk", shared=True, elapsed=0)
    assert decision.action == REVALIDATE


def test_conflicting_duplicate_age_directives_are_malformed():
    decision = _decide("max-age=10, max-age=900", shared=False, elapsed=1)
    assert decision.action == REVALIDATE
    assert decision.freshness_lifetime == 0


def test_identical_duplicate_age_directives_are_accepted():
    decision = _decide("max-age=10, max-age=10", shared=False, elapsed=1)
    assert decision.action == STORE_FRESH


def test_age_values_above_2_31_clamp_to_2_31():
    assert parse_delta_seconds(str(2**31 + 1)) == MAX_DELTA_SECONDS
    assert parse_delta_seconds("99999999999999999999") == MAX_DELTA_SECONDS
    assert parse_delta_seconds(str(2**31)) == 2**31
    cc = parse_cache_control("max-age=5000000000")
    assert cc.max_age.seconds == 2**31


def test_malformed_age_header_is_treated_as_stale_without_crash():
    assert current_age("-3", stored_at=0, now=0) is None
    decision = _decide("max-age=60", age="nope", elapsed=0)
    assert decision.action == REVALIDATE
    assert decision.current_age is None
    assert decision.reason == "malformed-age"


def test_request_malformed_max_age_is_treated_as_zero():
    decision = _decide("max-age=60", request="max-age=-1", elapsed=1)
    assert decision.action == REVALIDATE
    assert decision.reason == "request-max-age-exceeded"


def test_none_headers_do_not_crash():
    decision = decide(
        request_cache_control=None,
        response_cache_control=None,
        shared=True,
        stored_at=0,
        now=0,
    )
    assert decision.action == REVALIDATE
