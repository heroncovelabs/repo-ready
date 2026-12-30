from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d30b_interval_merge_209 import (
    Interval,
    IntervalError,
    MergeReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract,
    summarize,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


# --- parse_timestamp -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-01-01T00:00:00Z", datetime(2024, 1, 1, tzinfo=UTC)),
        ("2024-01-01T00:00:00+00:00", datetime(2024, 1, 1, tzinfo=UTC)),
        ("2024-02-29T23:59:59.5Z", datetime(2024, 2, 29, 23, 59, 59, 500000, tzinfo=UTC)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=UTC)),
        ("9999-12-31T23:59:59.999999Z", datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)),
    ],
)
def test_parse_timestamp_valid(text: str, expected: datetime) -> None:
    result = parse_timestamp(text)
    assert result == expected
    assert result.tzinfo is UTC


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01 00:00:00Z",
        "2024-01-01T00:00:00z",
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-1-01T00:00:00Z",
        "24-01-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
        "0000-01-01T00:00:00Z",
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-32T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text: str) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T00:00:00Z", datetime(2024, 1, 1, tzinfo=UTC)])
def test_parse_timestamp_rejects_non_string(value: object) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(value)


# --- Interval --------------------------------------------------------------


def test_interval_normalises_zero_offset_timezone() -> None:
    zero = timezone(timedelta(0), "Z0")
    item = Interval(datetime(2024, 1, 1, tzinfo=zero), datetime(2024, 1, 2, tzinfo=zero))
    assert item.start.tzinfo is UTC
    assert item.end.tzinfo is UTC
    assert item.duration == timedelta(days=1)


def test_interval_smallest_positive_duration() -> None:
    item = Interval(at(0), at(0) + timedelta(microseconds=1))
    assert item.duration == timedelta(microseconds=1)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (at(1), at(1)),
        (at(2), at(1)),
        (datetime(2024, 1, 1), at(1)),
        (at(0), datetime(2024, 1, 1, 1)),
        (at(0), datetime(2024, 1, 1, 3, tzinfo=timezone(timedelta(hours=2)))),
        (date(2024, 1, 1), at(1)),
        ("2024-01-01T00:00:00Z", at(1)),
        (None, at(1)),
        (True, at(1)),
    ],
)
def test_interval_rejects_invalid_bounds(start: object, end: object) -> None:
    with pytest.raises(IntervalError):
        Interval(start, end)  # type: ignore[arg-type]


def test_interval_error_is_value_error() -> None:
    assert issubclass(IntervalError, ValueError)


# --- parse_interval / parse_intervals --------------------------------------


def test_parse_interval_from_strings_and_datetimes() -> None:
    assert parse_interval({"start": "2024-01-01T01:00:00Z", "end": at(2)}) == iv(1, 2)


@pytest.mark.parametrize(
    "record",
    [
        None,
        [at(1), at(2)],
        (at(1), at(2)),
        "2024-01-01T01:00:00Z/2024-01-01T02:00:00Z",
        {},
        {"start": "2024-01-01T01:00:00Z"},
        {"end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z", "note": "x"},
        {"start": "2024-01-01T01:00:00Z", "stop": "2024-01-01T02:00:00Z"},
        {"start": "", "end": "2024-01-01T02:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T25:00:00Z"},
        {"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": 0, "end": 3600},
        {"start": None, "end": "2024-01-01T02:00:00Z"},
        {1: "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
    ],
)
def test_parse_interval_rejects_malformed_records(record: object) -> None:
    with pytest.raises(IntervalError):
        parse_interval(record)


def test_parse_intervals_preserves_order() -> None:
    records = [
        {"start": "2024-01-01T03:00:00Z", "end": "2024-01-01T04:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
    ]
    assert parse_intervals(records) == (iv(3, 4), iv(1, 2))
    assert parse_intervals([]) == ()


def test_parse_intervals_reports_failing_index() -> None:
    records = [
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
        {"start": "2024-01-01T01:00:00Z"},
    ]
    with pytest.raises(IntervalError, match="record 1"):
        parse_intervals(records)


@pytest.mark.parametrize("records", [None, "abc", {"start": "x", "end": "y"}])
def test_parse_intervals_rejects_non_iterables(records: object) -> None:
    with pytest.raises(IntervalError):
        parse_intervals(records)  # type: ignore[arg-type]


# --- merge -----------------------------------------------------------------


def test_merge_empty() -> None:
    assert merge([]) == ()


def test_merge_overlapping_touching_and_disjoint() -> None:
    result = merge([iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 9)])
    assert result == (iv(1, 6), iv(8, 9))


def test_merge_nested_and_duplicates() -> None:
    assert merge([iv(1, 10), iv(2, 3), iv(1, 10), iv(9, 10)]) == (iv(1, 10),)


def test_merge_keeps_microsecond_gap() -> None:
    a = Interval(at(1), at(2))
    b = Interval(at(2) + timedelta(microseconds=1), at(3))
    assert merge([b, a]) == (a, b)


def test_merge_is_order_independent() -> None:
    items = [iv(7, 8), iv(1, 2), iv(3, 5), iv(4, 6), iv(2, 3)]
    expected = (iv(1, 6), iv(7, 8))
    assert merge(items) == expected
    assert merge(reversed(items)) == expected
    assert merge(sorted(items)) == expected


def test_merge_accepts_generator() -> None:
    assert merge(iv(h, h + 1) for h in (3, 1)) == (iv(1, 2), iv(3, 4))


@pytest.mark.parametrize(
    "intervals",
    [None, iv(1, 2), "abc", [iv(1, 2), None], [(at(1), at(2))], [{"start": at(1), "end": at(2)}]],
)
def test_merge_rejects_invalid_input(intervals: object) -> None:
    with pytest.raises(IntervalError):
        merge(intervals)  # type: ignore[arg-type]


# --- intersect -------------------------------------------------------------


def test_intersect_basic() -> None:
    left = [iv(1, 5), iv(8, 12)]
    right = [iv(3, 9), iv(11, 14)]
    assert intersect(left, right) == (iv(3, 5), iv(8, 9), iv(11, 12))


def test_intersect_touching_is_empty() -> None:
    assert intersect([iv(1, 2)], [iv(2, 3)]) == ()


def test_intersect_empty_sides() -> None:
    assert intersect([], [iv(1, 2)]) == ()
    assert intersect([iv(1, 2)], []) == ()


def test_intersect_unsorted_overlapping_inputs() -> None:
    assert intersect([iv(4, 6), iv(1, 5)], [iv(0, 2), iv(3, 4), iv(5, 23)]) == (
        iv(1, 2),
        iv(3, 4),
        iv(5, 6),
    )


def test_intersect_is_symmetric() -> None:
    left = [iv(1, 4), iv(6, 9)]
    right = [iv(2, 7)]
    assert intersect(left, right) == intersect(right, left) == (iv(2, 4), iv(6, 7))


def test_intersect_rejects_invalid_input() -> None:
    with pytest.raises(IntervalError, match="right"):
        intersect([iv(1, 2)], [None])


# --- subtract --------------------------------------------------------------


def test_subtract_splits_and_trims() -> None:
    assert subtract([iv(1, 10)], [iv(2, 3), iv(5, 7)]) == (iv(1, 2), iv(3, 5), iv(7, 10))


def test_subtract_full_cover_and_edges() -> None:
    assert subtract([iv(2, 4)], [iv(1, 5)]) == ()
    assert subtract([iv(2, 4)], [iv(2, 4)]) == ()
    assert subtract([iv(2, 6)], [iv(1, 3)]) == (iv(3, 6),)
    assert subtract([iv(2, 6)], [iv(5, 7)]) == (iv(2, 5),)


def test_subtract_touching_removes_nothing() -> None:
    assert subtract([iv(2, 4)], [iv(1, 2), iv(4, 5)]) == (iv(2, 4),)


def test_subtract_one_cut_spanning_several_intervals() -> None:
    assert subtract([iv(1, 3), iv(4, 6), iv(7, 9)], [iv(2, 8)]) == (iv(1, 2), iv(8, 9))


def test_subtract_empty_sides() -> None:
    assert subtract([], [iv(1, 2)]) == ()
    assert subtract([iv(2, 3), iv(1, 2)], []) == (iv(1, 3),)


def test_subtract_rejects_invalid_input() -> None:
    with pytest.raises(IntervalError, match="left"):
        subtract("abc", [])  # type: ignore[arg-type]


# --- gaps ------------------------------------------------------------------


def test_gaps_between_intervals() -> None:
    assert gaps([iv(6, 7), iv(1, 2), iv(3, 4), iv(2, 3)]) == (iv(4, 6),)


def test_gaps_empty_and_single() -> None:
    assert gaps([]) == ()
    assert gaps([iv(1, 2)]) == ()


def test_gaps_within_window_includes_edges() -> None:
    assert gaps([iv(2, 3), iv(5, 6)], within=iv(0, 8)) == (iv(0, 2), iv(3, 5), iv(6, 8))


def test_gaps_within_window_clips_outside_intervals() -> None:
    assert gaps([iv(0, 3), iv(6, 10)], within=iv(2, 8)) == (iv(3, 6),)
    assert gaps([iv(0, 10)], within=iv(2, 8)) == ()
    assert gaps([], within=iv(2, 8)) == (iv(2, 8),)


def test_gaps_rejects_invalid_window() -> None:
    with pytest.raises(IntervalError, match="within"):
        gaps([iv(1, 2)], within=(at(0), at(3)))  # type: ignore[arg-type]


# --- totals ----------------------------------------------------------------


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]) == timedelta(hours=4)
    assert total_duration([]) == timedelta(0)


def test_total_duration_exact_microseconds() -> None:
    item = Interval(at(0), at(0) + timedelta(seconds=1, microseconds=7))
    assert total_duration([item, item]) == timedelta(seconds=1, microseconds=7)


def test_summarize_reports_gaps_and_totals() -> None:
    report = summarize([iv(8, 9), iv(1, 3), iv(2, 4)])
    assert report == MergeReport(
        merged=(iv(1, 4), iv(8, 9)),
        gaps=(iv(4, 8),),
        covered=timedelta(hours=4),
        uncovered=timedelta(hours=4),
    )


def test_summarize_empty() -> None:
    assert summarize([]) == MergeReport(merged=(), gaps=(), covered=timedelta(0), uncovered=timedelta(0))


def test_summarize_across_days() -> None:
    first = Interval(parse_timestamp("2024-12-31T23:00:00Z"), parse_timestamp("2025-01-01T00:30:00Z"))
    second = Interval(parse_timestamp("2025-01-01T01:00:00Z"), parse_timestamp("2025-01-01T02:00:00Z"))
    report = summarize([second, first])
    assert report.merged == (first, second)
    assert report.gaps == (Interval(first.end, second.start),)
    assert report.covered == timedelta(hours=2, minutes=30)
    assert report.uncovered == timedelta(minutes=30)
