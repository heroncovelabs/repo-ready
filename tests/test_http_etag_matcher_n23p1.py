"""Tests for repo_ready.http_etag_matcher_n23p1."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.http_etag_matcher_n23p1 import (
    ETag,
    ETagError,
    evaluate_if_none_match,
    parse_etag,
    parse_if_none_match,
    strong_compare,
    weak_compare,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('"abc"', ETag("abc")),
        ('W/"abc"', ETag("abc", weak=True)),
        ('""', ETag("")),
        ('W/""', ETag("", weak=True)),
        ('"a,b"', ETag("a,b")),
        ('"a\\b"', ETag("a\\b")),
        ('"!#~"', ETag("!#~")),
        ('"\x80\xff"', ETag("\x80\xff")),
    ],
)
def test_parse_etag_valid_and_round_trips(text: str, expected: ETag) -> None:
    assert parse_etag(text) == expected
    assert str(expected) == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "*",
        "abc",
        '"abc',
        'abc"',
        '"',
        'w/"abc"',
        'W/abc',
        'W /"abc"',
        ' "abc"',
        '"abc" ',
        '"abc"\n',
        '"a b"',
        '"a\tb"',
        '"a"b"',
        '"a\x7fb"',
        '"\u0100"',
        '"a", "b"',
    ],
)
def test_parse_etag_malformed(text: str) -> None:
    with pytest.raises(ETagError):
        parse_etag(text)


@pytest.mark.parametrize("value", [None, 1, b'"a"'])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        parse_etag(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_if_none_match(value)  # type: ignore[arg-type]


def test_etag_constructor_validates() -> None:
    with pytest.raises(ETagError):
        ETag('a"b')
    with pytest.raises(TypeError):
        ETag(1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ETag("a", weak=1)  # type: ignore[arg-type]


def test_etag_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        ETag("a").opaque = "b"  # type: ignore[misc]


def test_error_is_a_value_error() -> None:
    assert issubclass(ETagError, ValueError)


# The comparison table from RFC 9110 section 8.8.3.2.
@pytest.mark.parametrize(
    ("first", "second", "strong", "weak"),
    [
        ('W/"1"', 'W/"1"', False, True),
        ('W/"1"', 'W/"2"', False, False),
        ('W/"1"', '"1"', False, True),
        ('"1"', 'W/"1"', False, True),
        ('"1"', '"1"', True, True),
        ('"1"', '"2"', False, False),
        ('"a"', '"A"', False, False),
    ],
)
def test_comparisons(first: str, second: str, strong: bool, weak: bool) -> None:
    assert strong_compare(first, second) is strong
    assert weak_compare(first, second) is weak
    assert strong_compare(parse_etag(first), parse_etag(second)) is strong
    assert weak_compare(parse_etag(first), parse_etag(second)) is weak


@pytest.mark.parametrize("compare", [strong_compare, weak_compare])
def test_comparisons_reject_invalid_input(compare) -> None:
    with pytest.raises(ETagError):
        compare('"a"', "a")
    with pytest.raises(TypeError):
        compare(None, '"a"')


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("*", None),
        (" \t* ", None),
        ("", ()),
        (" , ,\t", ()),
        ('"a"', (ETag("a"),)),
        ('"a", W/"b","c"', (ETag("a"), ETag("b", True), ETag("c"))),
        (' ,"a" ,, \t"b", ', (ETag("a"), ETag("b"))),
        ('"a,b", "c"', (ETag("a,b"), ETag("c"))),
        ('"*"', (ETag("*"),)),
        ('"a", "a"', (ETag("a"), ETag("a"))),
    ],
)
def test_parse_if_none_match_valid(
    header: str, expected: tuple[ETag, ...] | None
) -> None:
    assert parse_if_none_match(header) == expected


@pytest.mark.parametrize(
    "header",
    [
        "a",
        '"a" "b"',
        '"a""b"',
        '"a", b',
        '"a", "b',
        '*, "a"',
        '"a", *',
        "**",
        "*,",
        'w/"a"',
        '"a"\n',
        '"a";"b"',
    ],
)
def test_parse_if_none_match_malformed(header: str) -> None:
    with pytest.raises(ETagError):
        parse_if_none_match(header)


@pytest.mark.parametrize(
    ("header", "current", "expected"),
    [
        ('"a"', '"a"', False),
        ('W/"a"', '"a"', False),
        ('"a"', 'W/"a"', False),
        ('"x", "a"', ETag("a"), False),
        ('"x", "y"', '"a"', True),
        ("", '"a"', True),
        ("*", '"a"', False),
        ("*", None, True),
        ('"a"', None, True),
    ],
)
def test_evaluate_if_none_match(
    header: str, current: ETag | str | None, expected: bool
) -> None:
    assert evaluate_if_none_match(header, current) is expected


@pytest.mark.parametrize(
    ("header", "current"),
    [("bad", '"a"'), ("bad", None), ("*", "bad"), ('"a"', "bad")],
)
def test_evaluate_if_none_match_rejects_malformed(
    header: str, current: str | None
) -> None:
    with pytest.raises(ETagError):
        evaluate_if_none_match(header, current)


def test_evaluate_if_none_match_rejects_wrong_type() -> None:
    with pytest.raises(TypeError):
        evaluate_if_none_match('"a"', 1)  # type: ignore[arg-type]
