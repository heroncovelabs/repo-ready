from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_129 import (
    Interval,
    IntervalError,
    MergeResult,
    interval_from_record,
    intervals_from_records,
    intersect_intervals,
    merge_intervals,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 3, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


# --- parse_timestamp ---------------------------------------------------------


def test_parse_timestamp_z_and_offset() -> None:
    assert parse_timestamp("2024-03-01T09:30:00Z") == at(9, 30)
    assert parse_timestamp("2024-03-01T09:30:00+00:00") == at(9, 30)
    assert parse_timestamp("2024-03-01T09:30:00Z").tzinfo is UTC


def test_parse_timestamp_fraction() -> None:
    assert parse_timestamp("2024-03-01T00:00:00.5Z").microsecond == 500000
    assert parse_timestamp("2024-03-01T00:00:00.000001Z").microsecond == 1


def test_parse_timestamp_boundaries() -> None:
    assert parse_timestamp("0001-01-01T00:00:00Z") == datetime(1, 1, 1, tzinfo=UTC)
    assert parse_timestamp("9999-12-31T23:59:59.999999Z") == datetime(
        9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC
    )
    assert parse_timestamp("2024-02-29T00:00:00Z").day == 29


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-03-01T09:30:00",
        "2024-03-01T09:30:00z",
        "2024-03-01 09:30:00Z",
        "2024-03-01T09:30:00Z\n",
        " 2024-03-01T09:30:00Z",
        "2024-03-01T09:30Z",
        "2024-03-01T09:30:00.Z",
        "2024-03-01T09:30:00.1234567Z",
        "2024-03-01T09:30:00+01:00",
        "2024-03-01T09:30:00-00:00",
        "24-03-01T09:30:00Z",
        "2024-3-01T09:30:00Z",
        "2024-03-01T09:30:00ZZ",
        "２０２４-03-01T09:30:00Z",
        "0000-01-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2024-13-01T00:00:00Z",
        "2024-03-00T00:00:00Z",
        "2024-03-32T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-03-01T24:00:00Z",
        "2024-03-01T23:60:00Z",
        "2024-03-01T23:59:60Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text: str) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, 1.5, b"2024-03-01T00:00:00Z", at(1)])
def test_parse_timestamp_rejects_non_string(value: object) -> None:
    with pytest.raises(IntervalError, match="must be a string"):
        parse_timestamp(value)  # type: ignore[arg-type]


# --- Interval ----------------------------------------------------------------


def test_interval_duration_and_normalization() -> None:
    offset_zero = timezone(timedelta(0), "Zulu")
    interval = Interval(datetime(2024, 3, 1, 9, tzinfo=offset_zero), at(10))
    assert interval.start.tzinfo is UTC
    assert interval.duration == timedelta(hours=1)


def test_interval_smallest_positive_duration() -> None:
    start = at(9)
    assert Interval(start, start + timedelta(microseconds=1)).duration == timedelta(
        microseconds=1
    )


def test_interval_rejects_empty_and_inverted() -> None:
    with pytest.raises(IntervalError, match="before end"):
        Interval(at(9), at(9))
    with pytest.raises(IntervalError, match="before end"):
        Interval(at(10), at(9))


def test_interval_rejects_naive_and_non_utc() -> None:
    with pytest.raises(IntervalError, match="timezone-aware"):
        Interval(datetime(2024, 3, 1, 9), at(10))
    with pytest.raises(IntervalError, match="zero UTC offset"):
        Interval(at(9), datetime(2024, 3, 1, 12, tzinfo=timezone(timedelta(hours=1))))


@pytest.mark.parametrize("value", [None, "2024-03-01T09:00:00Z", 0, datetime(2024, 3, 1).date()])
def test_interval_rejects_non_datetime(value: object) -> None:
    with pytest.raises(IntervalError, match="must be a datetime"):
        Interval(value, at(10))  # type: ignore[arg-type]


def test_interval_is_frozen() -> None:
    interval = iv(9, 10)
    with pytest.raises(AttributeError):
        interval.start = at(8)  # type: ignore[misc]


# --- records -----------------------------------------------------------------


def test_interval_from_record_strings_and_datetimes() -> None:
    assert interval_from_record(
        {"start": "2024-03-01T09:00:00Z", "end": at(10)}
    ) == iv(9, 10)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"start": "2024-03-01T09:00:00Z"}, "missing"),
        ({"start": "2024-03-01T09:00:00Z", "end": "2024-03-01T10:00:00Z", "x": 1}, "extra"),
        ({}, "missing"),
        ({"start": "bad", "end": "2024-03-01T10:00:00Z"}, "start: invalid"),
        ({"start": "2024-03-01T09:00:00Z", "end": 5}, "end must be a datetime"),
        ({"start": "2024-03-01T10:00:00Z", "end": "2024-03-01T10:00:00Z"}, "before end"),
    ],
)
def test_interval_from_record_rejects_malformed(record: dict, message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        interval_from_record(record)


@pytest.mark.parametrize("record", [None, [], ("start", "end"), "start"])
def test_interval_from_record_rejects_non_mapping(record: object) -> None:
    with pytest.raises(IntervalError, match="must be a mapping"):
        interval_from_record(record)  # type: ignore[arg-type]


def test_intervals_from_records_reports_index() -> None:
    records = [
        {"start": "2024-03-01T09:00:00Z", "end": "2024-03-01T10:00:00Z"},
        {"start": "2024-03-01T11:00:00Z", "end": "nope"},
    ]
    with pytest.raises(IntervalError, match="record 1: end"):
        intervals_from_records(records)
    assert intervals_from_records(records[:1]) == (iv(9, 10),)
    assert intervals_from_records([]) == ()


# --- merge -------------------------------------------------------------------


def test_merge_empty() -> None:
    assert merge_intervals([]) == MergeResult((), (), timedelta(0), timedelta(0))


def test_merge_overlapping_touching_and_gaps() -> None:
    result = merge_intervals([iv(13, 14), iv(9, 10), iv(10, 11), iv(9, 10), iv(10, 12), iv(16, 17)])
    assert result.intervals == (iv(9, 12), iv(13, 14), iv(16, 17))
    assert result.gaps == (iv(12, 13), iv(14, 16))
    assert result.covered == timedelta(hours=5)
    assert result.gap_total == timedelta(hours=3)


def test_merge_contained_interval() -> None:
    result = merge_intervals([iv(9, 17), iv(10, 11)])
    assert result.intervals == (iv(9, 17),)
    assert result.gaps == ()


def test_merge_is_order_independent() -> None:
    items = [iv(15, 16), iv(9, 11), iv(10, 12), iv(13, 14)]
    assert merge_intervals(items) == merge_intervals(reversed(items))
    assert merge_intervals(iter(items)) == merge_intervals(tuple(sorted(items)))


def test_merge_microsecond_gap_is_reported() -> None:
    first = Interval(at(9), at(10))
    second = Interval(at(10) + timedelta(microseconds=1), at(11))
    result = merge_intervals([second, first])
    assert result.gaps == (Interval(at(10), at(10) + timedelta(microseconds=1)),)
    assert result.gap_total == timedelta(microseconds=1)


def test_total_duration() -> None:
    assert total_duration([]) == timedelta(0)
    assert total_duration([iv(9, 11), iv(10, 12), iv(14, 15)]) == timedelta(hours=4)


# --- intersect ---------------------------------------------------------------


def test_intersect_basic() -> None:
    left = [iv(9, 12), iv(14, 18)]
    right = [iv(11, 15), iv(17, 20)]
    assert intersect_intervals(left, right) == (iv(11, 12), iv(14, 15), iv(17, 18))
    assert intersect_intervals(right, left) == intersect_intervals(left, right)


def test_intersect_touching_is_empty() -> None:
    assert intersect_intervals([iv(9, 10)], [iv(10, 11)]) == ()


def test_intersect_empty_sides() -> None:
    assert intersect_intervals([], [iv(9, 10)]) == ()
    assert intersect_intervals([iv(9, 10)], []) == ()


def test_intersect_merges_overlapping_inputs_first() -> None:
    assert intersect_intervals([iv(9, 11), iv(10, 13)], [iv(8, 20)]) == (iv(9, 13),)


# --- subtract ----------------------------------------------------------------


def test_subtract_basic() -> None:
    base = [iv(9, 17)]
    removed = [iv(10, 11), iv(12, 13), iv(16, 18)]
    assert subtract_intervals(base, removed) == (iv(9, 10), iv(11, 12), iv(13, 16))


def test_subtract_everything_and_nothing() -> None:
    assert subtract_intervals([iv(9, 10)], [iv(8, 11)]) == ()
    assert subtract_intervals([iv(9, 10)], [iv(9, 10)]) == ()
    assert subtract_intervals([iv(9, 10)], []) == (iv(9, 10),)
    assert subtract_intervals([], [iv(9, 10)]) == ()


def test_subtract_touching_keeps_base() -> None:
    assert subtract_intervals([iv(9, 10)], [iv(8, 9), iv(10, 11)]) == (iv(9, 10),)


def test_subtract_one_cut_spanning_multiple_base_intervals() -> None:
    base = [iv(14, 16), iv(8, 10), iv(11, 13)]
    assert subtract_intervals(base, [iv(9, 15)]) == (iv(8, 9), iv(15, 16))


# --- invalid collections -----------------------------------------------------


@pytest.mark.parametrize("bad", [None, "abc", b"abc", {"start": 1, "end": 2}, 5])
def test_operations_reject_non_collections(bad: object) -> None:
    with pytest.raises(IntervalError, match="iterable"):
        merge_intervals(bad)  # type: ignore[arg-type]
    with pytest.raises(IntervalError, match="iterable"):
        intersect_intervals([iv(9, 10)], bad)  # type: ignore[arg-type]
    with pytest.raises(IntervalError, match="iterable"):
        subtract_intervals(bad, [])  # type: ignore[arg-type]
    with pytest.raises(IntervalError, match="iterable"):
        intervals_from_records(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, (at(9), at(10)), {"start": at(9), "end": at(10)}])
def test_operations_reject_non_interval_items(bad: object) -> None:
    with pytest.raises(IntervalError, match=r"intervals\[1\] must be an Interval"):
        merge_intervals([iv(9, 10), bad])  # type: ignore[list-item]
    with pytest.raises(IntervalError, match=r"removed\[0\] must be an Interval"):
        subtract_intervals([iv(9, 10)], [bad])  # type: ignore[list-item]
    with pytest.raises(IntervalError, match=r"left\[0\] must be an Interval"):
        intersect_intervals([bad], [])  # type: ignore[list-item]
