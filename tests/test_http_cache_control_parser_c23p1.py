import dataclasses

import pytest

from repo_ready.http_cache_control_parser_c23p1 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    CacheControlError,
    parse_cache_control,
)


def test_parses_all_supported_directives() -> None:
    result = parse_cache_control("max-age=60, s-maxage=120, no-store, public")
    assert result == CacheControl(max_age=60, s_maxage=120, no_store=True, public=True)


def test_private_without_field_names() -> None:
    assert parse_cache_control("private, max-age=0") == CacheControl(max_age=0, private=True)


def test_private_field_names_are_normalised_sorted_and_deduplicated() -> None:
    result = parse_cache_control('private="X-Token, Set-Cookie,set-cookie"')
    assert result.private is True
    assert result.private_fields == ("set-cookie", "x-token")


def test_private_accepts_token_argument() -> None:
    assert parse_cache_control("private=Set-Cookie").private_fields == ("set-cookie",)


@pytest.mark.parametrize("value", ["", "   ", ",", " , ,\t,"])
def test_empty_values_yield_defaults(value: str) -> None:
    assert parse_cache_control(value) == CacheControl()


def test_directive_names_are_case_insensitive() -> None:
    assert parse_cache_control("MAX-AGE=5, No-Store") == CacheControl(max_age=5, no_store=True)


def test_empty_list_elements_and_whitespace_are_skipped() -> None:
    assert parse_cache_control(" ,max-age=5 ,,\tpublic , ") == CacheControl(max_age=5, public=True)


def test_quoted_delta_seconds_are_accepted() -> None:
    assert parse_cache_control('max-age="30"').max_age == 30


def test_leading_zeros_are_accepted() -> None:
    assert parse_cache_control("s-maxage=007").s_maxage == 7


def test_large_delta_seconds_are_clamped() -> None:
    assert parse_cache_control("max-age=99999999999").max_age == MAX_DELTA_SECONDS
    assert parse_cache_control(f"max-age={MAX_DELTA_SECONDS}").max_age == MAX_DELTA_SECONDS
    assert parse_cache_control(f"max-age={MAX_DELTA_SECONDS - 1}").max_age == MAX_DELTA_SECONDS - 1


def test_unknown_directives_are_ignored() -> None:
    result = parse_cache_control('no-cache, must-revalidate, ext="a, b", max-age=1')
    assert result == CacheControl(max_age=1)


def test_unknown_directive_may_repeat() -> None:
    assert parse_cache_control("no-cache, no-cache") == CacheControl()


def test_quoted_string_escapes_are_unescaped() -> None:
    result = parse_cache_control('ext="a\\"b", private="x\\-y"')
    assert result.private_fields == ("x-y",)


def test_result_is_frozen() -> None:
    result = parse_cache_control("public")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.public = False  # type: ignore[misc]


def test_parsing_is_deterministic() -> None:
    value = 'private="b, a", max-age=10'
    assert parse_cache_control(value) == parse_cache_control(value)
    assert parse_cache_control(value) == parse_cache_control('max-age=10, private="A,B"')


def test_non_string_raises_type_error() -> None:
    with pytest.raises(TypeError, match="must be str"):
        parse_cache_control(b"max-age=1")  # type: ignore[arg-type]


def test_error_is_value_error() -> None:
    assert issubclass(CacheControlError, ValueError)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("max-age", "requires a delta-seconds argument"),
        ("s-maxage", "requires a delta-seconds argument"),
        ("max-age=", "expected argument of 'max-age'"),
        ("max-age=-1", "invalid delta-seconds '-1'"),
        ("max-age=1.5", "invalid delta-seconds '1.5'"),
        ("max-age=abc", "invalid delta-seconds 'abc'"),
        ('max-age=""', "invalid delta-seconds ''"),
        ('max-age=" 5"', "invalid delta-seconds ' 5'"),
        ("s-maxage=+3", "invalid delta-seconds '\\+3'"),
        ("max-age=١", "expected argument"),
    ],
)
def test_malformed_delta_seconds(value: str, message: str) -> None:
    with pytest.raises(CacheControlError, match=message):
        parse_cache_control(value)


@pytest.mark.parametrize("value", ["no-store=1", 'public="yes"', "no-store="])
def test_flag_directives_reject_arguments(value: str) -> None:
    with pytest.raises(CacheControlError):
        parse_cache_control(value)


@pytest.mark.parametrize(
    "value",
    ["max-age=1, max-age=2", "public, PUBLIC", "no-store, no-store", "private, private"],
)
def test_duplicate_directives_are_rejected(value: str) -> None:
    with pytest.raises(CacheControlError, match="duplicate directive"):
        parse_cache_control(value)


def test_public_and_private_conflict() -> None:
    with pytest.raises(CacheControlError, match="mutually exclusive"):
        parse_cache_control("public, private")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ('private=""', "empty field-name list"),
        ('private=" , "', "empty field-name list"),
        ('private="set cookie"', "invalid field name 'set cookie'"),
        ('private="a;b"', "invalid field name 'a;b'"),
    ],
)
def test_malformed_private_field_names(value: str, message: str) -> None:
    with pytest.raises(CacheControlError, match=message):
        parse_cache_control(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("max-age = 5", "unexpected character '='"),
        ("max-age= 5", "expected argument"),
        ("max age=5", "unexpected character 'a'"),
        ("public;", "unexpected character ';'"),
        ("=5", "expected directive name at position 0"),
        ("café", "unexpected character"),
        ('max-age="5" x', "unexpected character 'x'"),
        ('private="set-cookie', "unterminated quoted string"),
        ('private="a\\', "unterminated quoted string"),
        ('ext="a\nb"', "invalid character"),
        ("ext=\x00", "expected argument"),
    ],
)
def test_malformed_syntax(value: str, message: str) -> None:
    with pytest.raises(CacheControlError, match=message):
        parse_cache_control(value)


def test_malformed_unknown_directive_is_still_rejected() -> None:
    with pytest.raises(CacheControlError, match="unterminated quoted string"):
        parse_cache_control('max-age=1, ext="oops')
