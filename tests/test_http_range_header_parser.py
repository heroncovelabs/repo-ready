"""Tests for :mod:`repo_ready.http_range_header_parser`."""

from __future__ import annotations

import pytest

from repo_ready.http_range_header_parser import (
    ByteRange,
    RangeHeaderError,
    parse_range_header,
    parse_range_header_or_none,
)


class TestClosedRanges:
    def test_simple_closed_range(self) -> None:
        assert parse_range_header("bytes=0-4", 10) == ByteRange(0, 4)

    def test_closed_range_in_middle(self) -> None:
        assert parse_range_header("bytes=2-5", 10) == ByteRange(2, 5)

    def test_closed_range_covering_whole_entity(self) -> None:
        assert parse_range_header("bytes=0-9", 10) == ByteRange(0, 9)

    def test_closed_range_single_byte(self) -> None:
        assert parse_range_header("bytes=3-3", 10) == ByteRange(3, 3)

    def test_closed_range_last_byte(self) -> None:
        assert parse_range_header("bytes=9-9", 10) == ByteRange(9, 9)

    def test_closed_range_end_clamped_to_entity(self) -> None:
        assert parse_range_header("bytes=5-100", 10) == ByteRange(5, 9)

    def test_closed_range_end_clamped_by_one(self) -> None:
        assert parse_range_header("bytes=0-10", 10) == ByteRange(0, 9)

    def test_closed_range_entity_of_one_byte(self) -> None:
        assert parse_range_header("bytes=0-0", 1) == ByteRange(0, 0)

    def test_closed_range_large_offsets(self) -> None:
        assert parse_range_header("bytes=1000000-2000000", 10**9) == ByteRange(
            1000000, 2000000
        )

    def test_leading_zeros_are_accepted(self) -> None:
        assert parse_range_header("bytes=000-004", 10) == ByteRange(0, 4)


class TestOpenRanges:
    def test_open_range_from_zero(self) -> None:
        assert parse_range_header("bytes=0-", 10) == ByteRange(0, 9)

    def test_open_range_from_middle(self) -> None:
        assert parse_range_header("bytes=4-", 10) == ByteRange(4, 9)

    def test_open_range_last_byte(self) -> None:
        assert parse_range_header("bytes=9-", 10) == ByteRange(9, 9)

    def test_open_range_entity_of_one_byte(self) -> None:
        assert parse_range_header("bytes=0-", 1) == ByteRange(0, 0)

    def test_open_range_start_at_entity_length_is_unsatisfiable(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=10-", 10)

    def test_open_range_start_beyond_entity_is_unsatisfiable(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=11-", 10)


class TestSuffixRanges:
    def test_suffix_smaller_than_entity(self) -> None:
        assert parse_range_header("bytes=-3", 10) == ByteRange(7, 9)

    def test_suffix_equal_to_entity(self) -> None:
        assert parse_range_header("bytes=-10", 10) == ByteRange(0, 9)

    def test_suffix_larger_than_entity_is_clamped(self) -> None:
        assert parse_range_header("bytes=-100", 10) == ByteRange(0, 9)

    def test_suffix_of_one_byte(self) -> None:
        assert parse_range_header("bytes=-1", 10) == ByteRange(9, 9)

    def test_suffix_on_entity_of_one_byte(self) -> None:
        assert parse_range_header("bytes=-1", 1) == ByteRange(0, 0)

    def test_suffix_zero_is_unsatisfiable(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=-0", 10)

    def test_suffix_on_empty_entity_is_unsatisfiable(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=-1", 0)


class TestWhitespaceAndCase:
    def test_surrounding_whitespace_is_ignored(self) -> None:
        assert parse_range_header("  bytes=0-4  ", 10) == ByteRange(0, 4)

    def test_whitespace_around_spec_is_ignored(self) -> None:
        assert parse_range_header("bytes= 0-4 ", 10) == ByteRange(0, 4)

    def test_whitespace_around_unit_is_ignored(self) -> None:
        assert parse_range_header(" bytes =0-4", 10) == ByteRange(0, 4)

    def test_unit_is_case_insensitive(self) -> None:
        assert parse_range_header("BYTES=0-4", 10) == ByteRange(0, 4)
        assert parse_range_header("Bytes=-2", 10) == ByteRange(8, 9)

    def test_whitespace_inside_spec_is_rejected(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=1 - 2", 10)


class TestMalformedHeaders:
    @pytest.mark.parametrize(
        "header",
        [
            "",
            "   ",
            "bytes",
            "bytes=",
            "bytes=   ",
            "=0-4",
            "items=0-4",
            "bytes0-4",
            "bytes=abc",
            "bytes=0",
            "bytes=-",
            "bytes=--1",
            "bytes=1-2-3",
            "bytes=+1-2",
            "bytes=1-+2",
            "bytes=-+2",
            "bytes=1.0-2",
            "bytes=1_0-20",
            "bytes=0x1-2",
            "bytes=1-2,",
            "bytes=0-1,3-4",
            "bytes=\u0661-2",
            "bytes=1-2\n3",
            "bytes=1\n-2",
        ],
    )
    def test_malformed_headers_raise(self, header: str) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header(header, 10)

    def test_reversed_range_raises(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=5-4", 10)

    def test_start_beyond_entity_raises(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=10-20", 10)

    def test_any_range_on_empty_entity_raises(self) -> None:
        for header in ("bytes=0-0", "bytes=0-", "bytes=-1"):
            with pytest.raises(RangeHeaderError):
                parse_range_header(header, 0)

    def test_non_string_header_raises(self) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header(None, 10)  # type: ignore[arg-type]
        with pytest.raises(RangeHeaderError):
            parse_range_header(b"bytes=0-1", 10)  # type: ignore[arg-type]

    @pytest.mark.parametrize("total", [-1, 1.5, "10", True, None])
    def test_invalid_total_length_raises(self, total: object) -> None:
        with pytest.raises(RangeHeaderError):
            parse_range_header("bytes=0-1", total)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        assert issubclass(RangeHeaderError, ValueError)
        with pytest.raises(ValueError):
            parse_range_header("bytes=x", 10)


class TestByteRangeModel:
    def test_length(self) -> None:
        assert ByteRange(0, 4).length == 5
        assert ByteRange(9, 9).length == 1

    def test_as_header_round_trip(self) -> None:
        parsed = parse_range_header("bytes=-3", 10)
        assert parsed.as_header() == "bytes=7-9"
        assert parse_range_header(parsed.as_header(), 10) == parsed

    def test_as_tuple(self) -> None:
        assert ByteRange(2, 5).as_tuple() == (2, 5)

    def test_equality_and_hash(self) -> None:
        assert ByteRange(1, 2) == ByteRange(1, 2)
        assert hash(ByteRange(1, 2)) == hash(ByteRange(1, 2))
        assert ByteRange(1, 2) != ByteRange(1, 3)

    def test_ordering(self) -> None:
        assert ByteRange(0, 1) < ByteRange(0, 2) < ByteRange(1, 1)

    def test_immutable(self) -> None:
        with pytest.raises(Exception):
            ByteRange(0, 1).start = 5  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("start", "end"),
        [(-1, 2), (3, 2), (0, -1)],
    )
    def test_invalid_bounds_raise(self, start: int, end: int) -> None:
        with pytest.raises(RangeHeaderError):
            ByteRange(start, end)

    @pytest.mark.parametrize(("start", "end"), [(0.0, 1), (0, "1"), (True, 1)])
    def test_non_int_bounds_raise(self, start: object, end: object) -> None:
        with pytest.raises(RangeHeaderError):
            ByteRange(start, end)  # type: ignore[arg-type]


class TestOrNoneHelper:
    def test_valid_header_returns_range(self) -> None:
        assert parse_range_header_or_none("bytes=0-4", 10) == ByteRange(0, 4)

    @pytest.mark.parametrize(
        "header", ["", "bytes=", "bytes=5-4", "bytes=10-", "bytes=-0", "items=0-1"]
    )
    def test_invalid_header_returns_none(self, header: str) -> None:
        assert parse_range_header_or_none(header, 10) is None

    def test_invalid_total_returns_none(self) -> None:
        assert parse_range_header_or_none("bytes=0-1", -1) is None


class TestDeterminism:
    def test_repeated_calls_are_stable(self) -> None:
        results = {parse_range_header("bytes=-4", 20) for _ in range(5)}
        assert results == {ByteRange(16, 19)}

    def test_parsing_is_independent_of_call_order(self) -> None:
        first = parse_range_header("bytes=2-4", 10)
        parse_range_header("bytes=-1", 10)
        assert parse_range_header("bytes=2-4", 10) == first
