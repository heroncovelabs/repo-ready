import pytest

from repo_ready.http_cache_validator_d24a6_205 import (
    DELTA_SECONDS_CAP,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_REQUEST = CacheControl()


def test_parses_all_directives_case_insensitively() -> None:
    cc = parse_cache_control(
        "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
        "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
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


def test_parses_quoted_values_whitespace_and_unknown_directives() -> None:
    cc = parse_cache_control(' max-age = "300" , private="Set-Cookie, Foo", ext=1 ,, ')
    assert cc.max_age == 300
    assert cc.private is True
    assert cc.malformed == ()


def test_first_occurrence_wins_and_large_values_are_capped() -> None:
    assert parse_cache_control("max-age=10, max-age=99").max_age == 10
    assert parse_cache_control("max-age=99999999999").max_age == DELTA_SECONDS_CAP


def test_empty_or_missing_header_has_no_directives() -> None:
    assert parse_cache_control(None) == CacheControl()
    assert parse_cache_control("  ") == CacheControl()


@pytest.mark.parametrize(
    "header",
    [
        "max-age=-1",
        "max-age=1.5",
        "max-age=abc",
        "max-age=",
        "max-age",
        'max-age="-5"',
        "max-age=\N{FULLWIDTH DIGIT ONE}",
    ],
)
def test_malformed_age_directives_are_rejected(header: str) -> None:
    cc = parse_cache_control(header)
    assert cc.max_age is None
    assert cc.malformed == ("max-age",)


def test_malformed_directive_does_not_hide_valid_ones() -> None:
    cc = parse_cache_control("s-maxage=-3, stale-while-revalidate=x, max-age=40, public")
    assert cc.max_age == 40
    assert cc.public is True
    assert cc.malformed == ("s-maxage", "stale-while-revalidate")


@pytest.mark.parametrize("value", [None, "", "-1", "1e3", " 7 "])
def test_parse_delta_seconds(value: str | None) -> None:
    expected = 7 if value == " 7 " else None
    assert parse_delta_seconds(value) == expected


def test_s_maxage_overrides_max_age_only_for_shared_caches() -> None:
    response = parse_cache_control("max-age=60, s-maxage=600")
    assert freshness_lifetime(response, shared=True) == 600
    assert freshness_lifetime(response, shared=False) == 60
    assert decide(NO_REQUEST, response, 300, shared=True) is CacheAction.STORE_FRESH
    assert decide(NO_REQUEST, response, 300, shared=False) is CacheAction.REVALIDATE


def test_malformed_lifetime_makes_response_stale() -> None:
    response = parse_cache_control("max-age=600, s-maxage=-1")
    assert freshness_lifetime(response, shared=True) == 0
    assert freshness_lifetime(response, shared=False) == 600
    assert freshness_lifetime(parse_cache_control("max-age=1.5"), shared=False) == 0
    assert decide(NO_REQUEST, response, 10, shared=True) is CacheAction.REVALIDATE


def test_no_lifetime_directives_means_stale() -> None:
    assert freshness_lifetime(CacheControl(), shared=True) == 0
    assert decide(NO_REQUEST, CacheControl(), 0, shared=False) is CacheAction.REVALIDATE


def test_current_age_follows_rfc_9111_calculation() -> None:
    # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30
    age = current_age(date_value=95, request_time=98, response_time=100, now=130, age_value=10)
    assert age == 42


def test_current_age_ignores_missing_age_and_clock_skew() -> None:
    # Date in the future: apparent age clamps to 0, response delay is 1.
    age = current_age(date_value=200, request_time=99, response_time=100, now=110)
    assert age == 11


@pytest.mark.parametrize(
    "request_header, response_header",
    [
        ("", "no-store, max-age=600, immutable"),
        ("no-store", "max-age=600, public"),
        ("NO-STORE", "no-cache, stale-while-revalidate=600"),
    ],
)
def test_no_store_takes_precedence(request_header: str, response_header: str) -> None:
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    for shared in (True, False):
        assert decide(request, response, 0, shared=shared) is CacheAction.BYPASS


def test_private_bypasses_shared_cache_only() -> None:
    response = parse_cache_control("private, max-age=60")
    assert decide(NO_REQUEST, response, 10, shared=True) is CacheAction.BYPASS
    assert decide(NO_REQUEST, response, 10, shared=False) is CacheAction.STORE_FRESH


def test_response_no_cache_always_revalidates() -> None:
    response = parse_cache_control("no-cache, max-age=600, immutable")
    assert decide(NO_REQUEST, response, 0, shared=False) is CacheAction.REVALIDATE


def test_request_directives_force_revalidation() -> None:
    response = parse_cache_control("max-age=600")
    no_cache = parse_cache_control("no-cache")
    max_age = parse_cache_control("max-age=10")
    assert decide(no_cache, response, 5, shared=False) is CacheAction.REVALIDATE
    assert decide(max_age, response, 20, shared=False) is CacheAction.REVALIDATE
    assert decide(max_age, response, 10, shared=False) is CacheAction.STORE_FRESH


def test_immutable_fresh_response_skips_request_revalidation() -> None:
    response = parse_cache_control("max-age=600, immutable")
    request = parse_cache_control("no-cache")
    assert decide(request, response, 100, shared=False) is CacheAction.STORE_FRESH
    assert decide(request, response, 700, shared=False) is CacheAction.REVALIDATE


def test_stale_while_revalidate_window() -> None:
    response = parse_cache_control("max-age=60, stale-while-revalidate=30")
    assert decide(NO_REQUEST, response, 59, shared=False) is CacheAction.STORE_FRESH
    assert decide(NO_REQUEST, response, 60, shared=False) is CacheAction.SERVE_STALE
    assert decide(NO_REQUEST, response, 90, shared=False) is CacheAction.SERVE_STALE
    assert decide(NO_REQUEST, response, 91, shared=False) is CacheAction.REVALIDATE


def test_malformed_stale_while_revalidate_is_ignored() -> None:
    response = parse_cache_control("max-age=60, stale-while-revalidate=-30")
    assert decide(NO_REQUEST, response, 70, shared=False) is CacheAction.REVALIDATE


def test_action_values_are_stable_strings() -> None:
    assert [action.value for action in CacheAction] == [
        "store_fresh",
        "revalidate",
        "serve_stale",
        "bypass",
    ]
