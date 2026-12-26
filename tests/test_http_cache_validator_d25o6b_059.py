from repo_ready.http_cache_validator_d25o6b_059 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def test_parse_is_case_insensitive_and_reads_all_directives():
    cc = parse_cache_control("Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
                             "Stale-While-Revalidate=30, Immutable, Private, Public, Must-Revalidate")
    assert cc.max_age == 60
    assert cc.s_maxage == 120
    assert cc.stale_while_revalidate == 30
    assert cc.no_cache and cc.no_store and cc.immutable
    assert cc.private and cc.public and cc.must_revalidate
    assert cc.malformed == ()


def test_parse_none_and_empty_yield_defaults():
    assert parse_cache_control(None) == parse_cache_control("")
    cc = parse_cache_control(None)
    assert cc.max_age is None and not cc.no_store and cc.malformed == ()


def test_parse_accepts_multiple_header_values():
    cc = parse_cache_control(["max-age=10", "no-store"])
    assert cc.max_age == 10 and cc.no_store


def test_unknown_directives_are_ignored():
    cc = parse_cache_control("foo=bar, max-age=5, baz")
    assert cc.max_age == 5
    assert cc.malformed == ()


def test_malformed_negative_and_non_integer_ages_are_rejected_safely():
    cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, max-age=")
    assert cc.max_age is None
    assert cc.s_maxage is None
    assert cc.stale_while_revalidate is None
    assert set(cc.malformed) == {"max-age", "s-maxage", "stale-while-revalidate"}


def test_malformed_missing_equals_is_recorded():
    cc = parse_cache_control("max-age, s-maxage")
    assert cc.max_age is None and cc.s_maxage is None
    assert cc.malformed == ("max-age", "s-maxage")


def test_conflicting_duplicate_max_age_is_malformed():
    cc = parse_cache_control("max-age=10, max-age=20")
    assert cc.max_age is None
    assert cc.malformed == ("max-age",)


def test_repeated_identical_max_age_is_accepted():
    cc = parse_cache_control("max-age=10, max-age=10")
    assert cc.max_age == 10 and cc.malformed == ()


def test_parse_delta_seconds_edge_cases():
    assert parse_delta_seconds("0") == 0
    assert parse_delta_seconds(" 42 ") == 42
    assert parse_delta_seconds("-0") is None
    assert parse_delta_seconds("-5") is None
    assert parse_delta_seconds("+5") is None
    assert parse_delta_seconds("") is None
    assert parse_delta_seconds("1e3") is None
    assert parse_delta_seconds("\u00b2") is None
    assert parse_delta_seconds(None) is None
    assert parse_delta_seconds("9" * 10000) is None


def test_s_maxage_overrides_max_age_for_shared_cache_only():
    cc = parse_cache_control("max-age=60, s-maxage=600")
    assert freshness_lifetime(cc, shared=True) == 600
    assert freshness_lifetime(cc, shared=False) == 60


def test_freshness_lifetime_defaults_to_zero():
    assert freshness_lifetime(parse_cache_control(None), shared=True) == 0
    assert freshness_lifetime(parse_cache_control("s-maxage=0"), shared=True) == 0


def test_s_maxage_fresh_for_shared_but_stale_for_private_cache():
    res = "max-age=10, s-maxage=100"
    assert decide_cache_action(None, res, current_age=50, shared=True) == ACTION_STORE_FRESH
    assert decide_cache_action(None, res, current_age=50, shared=False) == ACTION_REVALIDATE


def test_no_store_takes_precedence_over_freshness():
    assert decide_cache_action(None, "no-store, max-age=100", current_age=0, shared=False) == ACTION_BYPASS
    assert decide_cache_action("no-store", "max-age=100", current_age=0, shared=True) == ACTION_BYPASS
    assert decide_cache_action("max-age=100", "NO-STORE", current_age=0, shared=False) == ACTION_BYPASS


def test_no_store_precedes_stale_while_revalidate():
    res = "no-store, max-age=0, stale-while-revalidate=100"
    assert decide_cache_action(None, res, current_age=10, shared=False) == ACTION_BYPASS


def test_private_response_bypasses_shared_cache_only():
    res = "private, max-age=100"
    assert decide_cache_action(None, res, current_age=0, shared=True) == ACTION_BYPASS
    assert decide_cache_action(None, res, current_age=0, shared=False) == ACTION_STORE_FRESH


def test_no_cache_forces_revalidation():
    assert decide_cache_action("no-cache", "max-age=100", current_age=0, shared=False) == ACTION_REVALIDATE
    assert decide_cache_action(None, "no-cache, max-age=100", current_age=0, shared=False) == ACTION_REVALIDATE


def test_request_max_age_limits_acceptable_age():
    assert decide_cache_action("max-age=5", "max-age=100", current_age=10, shared=False) == ACTION_REVALIDATE
    assert decide_cache_action("max-age=50", "max-age=100", current_age=10, shared=False) == ACTION_STORE_FRESH


def test_stale_while_revalidate_serves_stale_within_window():
    res = "max-age=10, stale-while-revalidate=30"
    assert decide_cache_action(None, res, current_age=5, shared=False) == ACTION_STORE_FRESH
    assert decide_cache_action(None, res, current_age=10, shared=False) == ACTION_SERVE_STALE
    assert decide_cache_action(None, res, current_age=40, shared=False) == ACTION_SERVE_STALE
    assert decide_cache_action(None, res, current_age=41, shared=False) == ACTION_REVALIDATE


def test_must_revalidate_disables_stale_while_revalidate():
    res = "max-age=10, stale-while-revalidate=30, must-revalidate"
    assert decide_cache_action(None, res, current_age=20, shared=False) == ACTION_REVALIDATE


def test_no_freshness_information_revalidates():
    assert decide_cache_action(None, None, current_age=0, shared=True) == ACTION_REVALIDATE


def test_malformed_max_age_does_not_grant_freshness():
    assert decide_cache_action(None, "max-age=-1", current_age=0, shared=False) == ACTION_REVALIDATE
    assert decide_cache_action(None, "max-age=abc", current_age=0, shared=False) == ACTION_REVALIDATE


def test_accepts_pre_parsed_objects():
    res = parse_cache_control("max-age=10")
    assert decide_cache_action(None, res, current_age=1, shared=False) == ACTION_STORE_FRESH


def test_current_age_basic_resident_time():
    age = compute_current_age(request_time=100, response_time=100, now=130, date=100)
    assert age == 30


def test_current_age_uses_age_header_and_ignores_malformed():
    assert compute_current_age(request_time=100, response_time=100, now=100, date=100,
                               age_header="20") == 20
    assert compute_current_age(request_time=100, response_time=100, now=100, date=100,
                               age_header="-20") == 0
    assert compute_current_age(request_time=100, response_time=100, now=100, date=100,
                               age_header="x") == 0


def test_current_age_uses_apparent_age_when_date_is_old():
    # Date is 50s before the response arrived -> apparent age 50 dominates.
    age = compute_current_age(request_time=100, response_time=100, now=100, date=50,
                              age_header="5")
    assert age == 50


def test_current_age_never_negative():
    assert compute_current_age(request_time=100, response_time=100, now=50, date=200) == 0
