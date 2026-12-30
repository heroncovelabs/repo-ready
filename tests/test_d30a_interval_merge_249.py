from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_249 import (
    Interval,
    IntervalError,
    IntervalReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    parse_timestamp,
    subtract,
    summarize,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


# --- parse_timestamp -------------------------------------------------------


def test_parse_timestamp_basic() -> None:
    assert parse_timestamp("2024-02-29T23:59:59Z") == datetime(
        2024, 2, 29, 23, 59, 59, tzinfo=UTC
    )


def test_parse_timestamp_fraction_is_exact() -> None:
    assert parse_timestamp("2024-01-01T00:00:00.5Z").microsecond == 500000
    assert parse_timestamp("2024-01-01T00:00:00.000001Z").microsecond == 1


def test_parse_timestamp_returns_utc() -> None:
    assert parse_timestamp("2024-01-01T00:00:00Z").tzinfo is UTC


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00:00+00:00",
        "2024-01-01T00:00:00z",
        "2024-01-01 00:00:00Z",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-1-01T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-00T00:00:00Z",
        "0000-01-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text: str) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T00:00:00Z", ts(1)])
def test_parse_timestamp_rejects_non_string(value: object) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(value)  # type: ignore[arg-type]


# --- Interval --------------------------------------------------------------


def test_interval_duration() -> None:
    assert iv(1, 3).duration == timedelta(hours=2)


def test_interval_normalizes_zero_offset_to_utc() -> None:
    zero = timezone(timedelta(0), "Z0")
    interval = Interval(datetime(2024, 1, 1, tzinfo=zero), datetime(2024, 1, 2, tzinfo=zero))
    assert interval.start.tzinfo is UTC
    assert interval.end.tzinfo is UTC


def test_interval_rejects_empty_and_reversed() -> None:
    with pytest.raises(IntervalError):
        iv(1, 1)
    with pytest.raises(IntervalError):
        iv(2, 1)


def test_interval_rejects_naive_and_offset() -> None:
    with pytest.raises(IntervalError):
        Interval(datetime(2024, 1, 1), ts(1))
    with pytest.raises(IntervalError):
        Interval(ts(0), datetime(2024, 1, 1, 5))
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(IntervalError):
        Interval(datetime(2024, 1, 1, tzinfo=plus_one), ts(5))


@pytest.mark.parametrize("bad", [None, "2024-01-01T00:00:00Z", 0, True, date(2024, 1, 1)])
def test_interval_rejects_non_datetime(bad: object) -> None:
    with pytest.raises(IntervalError):
        Interval(bad, ts(1))  # type: ignore[arg-type]
    with pytest.raises(IntervalError):
        Interval(ts(1), bad)  # type: ignore[arg-type]


def test_interval_error_is_value_error() -> None:
    assert issubclass(IntervalError, ValueError)


# --- parse_interval --------------------------------------------------------


def test_parse_interval_from_strings() -> None:
    record = {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"}
    assert parse_interval(record) == iv(1, 2)


def test_parse_interval_from_datetimes() -> None:
    assert parse_interval({"start": ts(1), "end": ts(2)}) == iv(1, 2)


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"start": "2024-01-01T01:00:00Z"},
        {"end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z", "id": 1},
        {"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T01:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": ""},
        {"start": "bad", "end": "2024-01-01T02:00:00Z"},
        {"start": None, "end": "2024-01-01T02:00:00Z"},
        {"start": "2024-01-01T01:00:00Z", "end": 7200},
    ],
)
def test_parse_interval_rejects_malformed_records(record: dict[str, object]) -> None:
    with pytest.raises(IntervalError):
        parse_interval(record)


@pytest.mark.parametrize("record", [None, [], ("a", "b"), "start,end"])
def test_parse_interval_rejects_non_mapping(record: object) -> None:
    with pytest.raises(IntervalError):
        parse_interval(record)  # type: ignore[arg-type]


# --- merge -----------------------------------------------------------------


def test_merge_empty() -> None:
    assert merge([]) == []


def test_merge_overlapping_and_adjacent() -> None:
    assert merge([iv(1, 3), iv(2, 4), iv(4, 5), iv(7, 8)]) == [iv(1, 5), iv(7, 8)]


def test_merge_contained_interval() -> None:
    assert merge([iv(1, 10), iv(2, 3)]) == [iv(1, 10)]


def test_merge_duplicates() -> None:
    assert merge([iv(1, 2), iv(1, 2)]) == [iv(1, 2)]


def test_merge_is_order_independent() -> None:
    items = [iv(9, 10), iv(1, 2), iv(5, 7), iv(6, 8), iv(2, 3)]
    expected = [iv(1, 3), iv(5, 8), iv(9, 10)]
    assert merge(items) == expected
    assert merge(reversed(items)) == expected
    assert merge(iter(items)) == expected


def test_merge_keeps_microsecond_gap() -> None:
    a = Interval(ts(1), ts(2))
    b = Interval(ts(2) + timedelta(microseconds=1), ts(3))
    assert merge([a, b]) == [a, b]


@pytest.mark.parametrize("bad", [None, "intervals", {"start": "x"}, 5])
def test_merge_rejects_non_iterable(bad: object) -> None:
    with pytest.raises(IntervalError):
        merge(bad)  # type: ignore[arg-type]


def test_merge_rejects_non_interval_items() -> None:
    with pytest.raises(IntervalError, match=r"intervals\[1\]"):
        merge([iv(1, 2), (ts(2), ts(3))])  # type: ignore[list-item]


# --- intersect -------------------------------------------------------------


def test_intersect_empty_inputs() -> None:
    assert intersect([], [iv(1, 2)]) == []
    assert intersect([iv(1, 2)], []) == []


def test_intersect_overlaps() -> None:
    left = [iv(1, 5), iv(8, 12)]
    right = [iv(3, 9), iv(11, 14)]
    assert intersect(left, right) == [iv(3, 5), iv(8, 9), iv(11, 12)]


def test_intersect_adjacent_is_empty() -> None:
    assert intersect([iv(1, 2)], [iv(2, 3)]) == []


def test_intersect_is_symmetric_and_merges_inputs() -> None:
    left = [iv(4, 6), iv(1, 3), iv(2, 5)]
    right = [iv(0, 2), iv(5, 7)]
    assert intersect(left, right) == intersect(right, left) == [iv(1, 2), iv(5, 6)]


def test_intersect_rejects_bad_items() -> None:
    with pytest.raises(IntervalError):
        intersect([iv(1, 2)], [None])  # type: ignore[list-item]


# --- subtract --------------------------------------------------------------


def test_subtract_empty_inputs() -> None:
    assert subtract([], [iv(1, 2)]) == []
    assert subtract([iv(1, 2)], []) == [iv(1, 2)]


def test_subtract_middle_splits() -> None:
    assert subtract([iv(1, 10)], [iv(3, 4), iv(6, 7)]) == [iv(1, 3), iv(4, 6), iv(7, 10)]


def test_subtract_edges_and_full_cover() -> None:
    assert subtract([iv(1, 5)], [iv(0, 2), iv(4, 6)]) == [iv(2, 4)]
    assert subtract([iv(1, 5)], [iv(1, 5)]) == []
    assert subtract([iv(1, 5)], [iv(0, 6)]) == []


def test_subtract_adjacent_removal_has_no_effect() -> None:
    assert subtract([iv(2, 4)], [iv(0, 2), iv(4, 6)]) == [iv(2, 4)]


def test_subtract_removal_spanning_several_intervals() -> None:
    left = [iv(1, 3), iv(4, 6), iv(7, 9)]
    assert subtract(left, [iv(2, 8)]) == [iv(1, 2), iv(8, 9)]


def test_subtract_rejects_bad_items() -> None:
    with pytest.raises(IntervalError):
        subtract(["x"], [iv(1, 2)])  # type: ignore[list-item]


# --- gaps ------------------------------------------------------------------


def test_gaps_empty() -> None:
    assert gaps([]) == []
    assert gaps([], within=iv(1, 2)) == [iv(1, 2)]


def test_gaps_between_intervals() -> None:
    assert gaps([iv(5, 6), iv(1, 2), iv(2, 3)]) == [iv(3, 5)]


def test_gaps_within_window_includes_edges() -> None:
    assert gaps([iv(2, 3), iv(5, 6)], within=iv(1, 8)) == [iv(1, 2), iv(3, 5), iv(6, 8)]


def test_gaps_within_window_clips_outside_intervals() -> None:
    assert gaps([iv(0, 2), iv(7, 9)], within=iv(1, 8)) == [iv(2, 7)]


def test_gaps_exact_microseconds() -> None:
    a = Interval(ts(1), ts(2))
    b = Interval(ts(2) + timedelta(microseconds=3), ts(3))
    assert gaps([a, b])[0].duration == timedelta(microseconds=3)


def test_gaps_rejects_bad_window() -> None:
    with pytest.raises(IntervalError):
        gaps([iv(1, 2)], within=(ts(0), ts(3)))  # type: ignore[arg-type]


# --- totals and summary ----------------------------------------------------


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([]) == timedelta(0)
    assert total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]) == timedelta(hours=4)


def test_summarize() -> None:
    report = summarize([iv(6, 7), iv(1, 3), iv(2, 4)])
    assert report == IntervalReport(
        merged=(iv(1, 4), iv(6, 7)),
        gaps=(iv(4, 6),),
        covered=timedelta(hours=4),
        uncovered=timedelta(hours=2),
    )


def test_summarize_empty() -> None:
    assert summarize([]) == IntervalReport((), (), timedelta(0), timedelta(0))


def test_boundary_datetimes() -> None:
    low = Interval(datetime.min.replace(tzinfo=UTC), ts(0))
    high = Interval(ts(0), datetime.max.replace(tzinfo=UTC))
    assert merge([high, low]) == [Interval(low.start, high.end)]
    assert parse_timestamp("9999-12-31T23:59:59.999999Z") == high.end
    assert parse_timestamp("0001-01-01T00:00:00Z") == low.start
