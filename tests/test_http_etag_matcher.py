import pytest

from repo_ready.http_etag_matcher import (
    ETag,
    evaluate_if_none_match,
    parse_etag,
    parse_etag_list,
    strong_compare,
    weak_compare,
)


class TestParseETag:
    def test_strong(self) -> None:
        tag = parse_etag('"abc"')
        assert tag == ETag(opaque="abc", weak=False)
        assert tag.weak is False

    def test_weak(self) -> None:
        tag = parse_etag('W/"abc"')
        assert tag == ETag(opaque="abc", weak=True)
        assert tag.weak is True

    def test_empty_opaque(self) -> None:
        assert parse_etag('""') == ETag(opaque="", weak=False)
        assert parse_etag('W/""') == ETag(opaque="", weak=True)

    def test_surrounding_whitespace(self) -> None:
        assert parse_etag('  "abc" \t') == ETag(opaque="abc", weak=False)

    def test_special_characters_allowed(self) -> None:
        assert parse_etag('"a!b#c~d"').opaque == "a!b#c~d"

    def test_str_roundtrip(self) -> None:
        assert str(parse_etag('"abc"')) == '"abc"'
        assert str(parse_etag('W/"abc"')) == 'W/"abc"'

    @pytest.mark.parametrize(
        "value",
        [
            "",
            "   ",
            "abc",
            '"abc',
            'abc"',
            'W/abc',
            'w/"abc"',
            'W/"a"b"',
            '"a b"',
            '"a\tb"',
            '"a"b"',
        ],
    )
    def test_invalid(self, value: str) -> None:
        with pytest.raises(ValueError):
            parse_etag(value)

    def test_non_string(self) -> None:
        with pytest.raises(ValueError):
            parse_etag(123)  # type: ignore[arg-type]


class TestParseETagList:
    def test_empty(self) -> None:
        assert parse_etag_list("") == (False, [])
        assert parse_etag_list("   ") == (False, [])

    def test_wildcard(self) -> None:
        assert parse_etag_list("*") == (True, [])
        assert parse_etag_list("  *  ") == (True, [])

    def test_single(self) -> None:
        assert parse_etag_list('"a"') == (False, [ETag("a", False)])

    def test_multiple(self) -> None:
        wildcard, tags = parse_etag_list('"a", W/"b" ,"c"')
        assert wildcard is False
        assert tags == [ETag("a", False), ETag("b", True), ETag("c", False)]

    @pytest.mark.parametrize(
        "value",
        ['"a",', ', "a"', '"a",, "b"', '"a" "b"', "*,", "a", 'W/"a", b'],
    )
    def test_invalid(self, value: str) -> None:
        with pytest.raises(ValueError):
            parse_etag_list(value)

    def test_non_string(self) -> None:
        with pytest.raises(ValueError):
            parse_etag_list(None)  # type: ignore[arg-type]


class TestComparisons:
    def test_strong_equal(self) -> None:
        assert strong_compare(ETag("a"), ETag("a")) is True

    def test_strong_weak_never_matches(self) -> None:
        assert strong_compare(ETag("a", True), ETag("a")) is False
        assert strong_compare(ETag("a"), ETag("a", True)) is False
        assert strong_compare(ETag("a", True), ETag("a", True)) is False

    def test_strong_different(self) -> None:
        assert strong_compare(ETag("a"), ETag("b")) is False

    def test_weak_equal(self) -> None:
        assert weak_compare(ETag("a"), ETag("a")) is True
        assert weak_compare(ETag("a", True), ETag("a")) is True
        assert weak_compare(ETag("a"), ETag("a", True)) is True
        assert weak_compare(ETag("a", True), ETag("a", True)) is True

    def test_weak_different(self) -> None:
        assert weak_compare(ETag("a"), ETag("b")) is False
        assert weak_compare(ETag("a", True), ETag("b", True)) is False

    def test_case_sensitive(self) -> None:
        assert weak_compare(ETag("A"), ETag("a")) is False


class TestEvaluateIfNoneMatch:
    def test_missing_header(self) -> None:
        assert evaluate_if_none_match(None, ETag("a")) is False  # type: ignore[arg-type]
        assert evaluate_if_none_match("", ETag("a")) is False

    def test_wildcard_with_representation(self) -> None:
        assert evaluate_if_none_match("*", ETag("a")) is True

    def test_wildcard_without_representation(self) -> None:
        assert evaluate_if_none_match("*", None) is False

    def test_strong_match(self) -> None:
        assert evaluate_if_none_match('"a"', ETag("a")) is True

    def test_weak_header_matches_strong_current(self) -> None:
        assert evaluate_if_none_match('W/"a"', ETag("a")) is True

    def test_strong_header_matches_weak_current(self) -> None:
        assert evaluate_if_none_match('"a"', ETag("a", True)) is True

    def test_list_match(self) -> None:
        assert evaluate_if_none_match('"x", "a", W/"y"', ETag("a")) is True

    def test_no_match(self) -> None:
        assert evaluate_if_none_match('"x", "y"', ETag("a")) is False

    def test_no_current_representation(self) -> None:
        assert evaluate_if_none_match('"a"', None) is False

    def test_current_as_string(self) -> None:
        assert evaluate_if_none_match('"a"', '"a"') is True
        assert evaluate_if_none_match('"a"', 'W/"a"') is True
        assert evaluate_if_none_match('"a"', '"b"') is False

    def test_invalid_header(self) -> None:
        with pytest.raises(ValueError):
            evaluate_if_none_match("a", ETag("a"))

    def test_invalid_current(self) -> None:
        with pytest.raises(ValueError):
            evaluate_if_none_match('"a"', "a")

    def test_deterministic(self) -> None:
        results = {evaluate_if_none_match('"a", "b"', ETag("b")) for _ in range(5)}
        assert results == {True}
