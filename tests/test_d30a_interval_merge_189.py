from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d30a_interval_merge_189 import (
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

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


# --- parse_timestamp -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-01-01T00:00:00Z", datetime(2024, 1, 1, tzinfo=timezone.utc)),
        ("2024-02-29T23:59:59+00:00", datetime(2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc)),
        ("2024-01-01T00:00:00.5Z", datetime(2024, 1, 1, 0, 0, 0, 500000, tzinfo=timezone.utc)),
        ("2024-01-01T00:00:00.000001Z", datetime(2024, 1, 1, 0, 0, 0, 1, tzinfo=timezone.utc)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=timezone.utc)),
        ("9999-12-31T23:59:59.999999Z", datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)),
    ],
)
def test_parse_timestamp_valid(text: str, expected: datetime) -> None:
    assert parse_timestamp(text) == expected
    assert parse_timestamp(text).tzinfo is timezone.utc


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01T00:00:00",
        "2024-01-01T00:00:00Z\n",
        " 2024-01-01T00:00:00Z",
        "2024-01-01 00:00:00Z",
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-00:00",
        "2024-01-01T00:00:00.Z",
        "2024-01-01T00:00:00.1234567Z",
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-32T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
        "0000-01-01T00:00:00Z",
        "2024-1-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
        "2024-01-01t00:00:00z",
    ],
)
def test_parse_timestamp_rejects_malformed(text: str) -> None:
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 0, b"2024-01-01T00:00:00Z", BASE])
def test_parse_timestamp_rejects_non_string(value: object) -> None:
    with pytest.raises(IntervalError, match="must be a string"):
        parse_timestamp(value)  # type: ignore[arg-type]


# --- Interval --------------------------------------------------------------


def test_interval_duration_and_normalised_tz() -> None:
    plus_zero = timezone(timedelta(0), "UTC+0")
    interval = Interval(datetime(2024, 1, 1, tzinfo=plus_zero), datetime(2024, 1, 1, 1, tzinfo=plus_zero))
    assert interval.duration == timedelta(hours=1)
    assert interval.start.tzinfo is timezone.utc
    assert interval.end.tzinfo is timezone.utc


def test_interval_is_frozen() -> None:
    interval = iv(0, 1)
    with pytest.raises(AttributeError):
        interval.start = at(5)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (at(0), at(0), "before end"),
        (at(5), at(0), "before end"),
        (datetime(2024, 1, 1), at(5), "timezone-aware UTC"),
        (at(0), datetime(2024, 1, 2), "timezone-aware UTC"),
        (datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=1))), at(120), "timezone-aware UTC"),
        ("2024-01-01T00:00:00Z", at(5), "must be a datetime"),
        (date(2024, 1, 1), at(5), "must be a datetime"),
        (at(0), 1704067200, "must be a datetime"),
        (None, at(5), "must be a datetime"),
    ],
)
def test_interval_rejects_invalid(start: object, end: object, message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        Interval(start, end)  # type: ignore[arg-type]


def test_interval_error_is_value_error() -> None:
    assert issubclass(IntervalError, ValueError)


# --- parse_interval --------------------------------------------------------


def test_parse_interval_from_strings_and_datetimes() -> None:
    assert parse_interval({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T00:10:00+00:00"}) == iv(0, 10)
    assert parse_interval({"start": at(0), "end": "2024-01-01T00:10:00Z"}) == iv(0, 10)


def test_parse_interval_passes_instances_through() -> None:
    interval = iv(0, 10)
    assert parse_interval(interval) is interval


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"start": "2024-01-01T00:00:00Z"}, "missing=\\['end'\\]"),
        ({"end": "2024-01-01T00:00:00Z"}, "missing=\\['start'\\]"),
        ({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z", "tag": "x"}, "extra=\\['tag'\\]"),
        ({}, "keys mismatch"),
        ({"start": "", "end": "2024-01-01T01:00:00Z"}, "invalid UTC timestamp"),
        ({"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T25:00:00Z"}, "invalid UTC timestamp"),
        ({"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T00:00:00Z"}, "before end"),
        ({"start": None, "end": "2024-01-01T00:00:00Z"}, "must be a datetime"),
        (("2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"), "must be a mapping"),
        ("2024-01-01T00:00:00Z", "must be a mapping"),
        (None, "must be a mapping"),
    ],
)
def test_parse_interval_rejects_malformed(record: object, message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)  # type: ignore[arg-type]


# --- merge -----------------------------------------------------------------


def test_merge_empty() -> None:
    assert merge([]) == []
    assert merge(iter(())) == []


def test_merge_overlapping_touching_and_disjoint() -> None:
    records = [iv(30, 40), iv(0, 10), iv(5, 15), iv(15, 20), iv(50, 60), iv(52, 55)]
    assert merge(records) == [iv(0, 20), iv(30, 40), iv(50, 60)]


def test_merge_is_order_independent() -> None:
    records = [iv(0, 10), iv(8, 12), iv(20, 25), iv(25, 26), iv(40, 41)]
    expected = merge(records)
    assert merge(reversed(records)) == expected
    assert merge(sorted(records, key=lambda i: i.end, reverse=True)) == expected


def test_merge_keeps_one_microsecond_gap() -> None:
    one_us = timedelta(microseconds=1)
    first = Interval(at(0), at(10))
    second = Interval(at(10) + one_us, at(20))
    assert merge([second, first]) == [first, second]


def test_merge_duplicates_and_containment() -> None:
    assert merge([iv(0, 10), iv(0, 10), iv(2, 3)]) == [iv(0, 10)]


def test_merge_accepts_mapping_records() -> None:
    records = [
        {"start": "2024-01-01T00:05:00Z", "end": "2024-01-01T00:15:00Z"},
        {"start": at(0), "end": at(10)},
    ]
    assert merge(records) == [iv(0, 15)]


def test_merge_reports_failing_record_index() -> None:
    records = [iv(0, 1), {"start": "bad", "end": "2024-01-01T00:00:00Z"}]
    with pytest.raises(IntervalError, match="^record 1: invalid UTC timestamp"):
        merge(records)


@pytest.mark.parametrize("records", ["2024-01-01T00:00:00Z", b"x", {"start": "a", "end": "b"}, None, 5])
def test_merge_rejects_non_iterable_collections(records: object) -> None:
    with pytest.raises(IntervalError, match="iterable of records"):
        merge(records)  # type: ignore[arg-type]


# --- intersect -------------------------------------------------------------


def test_intersect_basic() -> None:
    left = [iv(0, 10), iv(20, 30)]
    right = [iv(5, 25)]
    assert intersect(left, right) == [iv(5, 10), iv(20, 25)]
    assert intersect(right, left) == [iv(5, 10), iv(20, 25)]


def test_intersect_touching_is_empty() -> None:
    assert intersect([iv(0, 10)], [iv(10, 20)]) == []


def test_intersect_empty_inputs() -> None:
    assert intersect([], [iv(0, 10)]) == []
    assert intersect([iv(0, 10)], []) == []
    assert intersect([], []) == []


def test_intersect_containment_and_many_pieces() -> None:
    assert intersect([iv(0, 100)], [iv(10, 20), iv(30, 40), iv(90, 120)]) == [iv(10, 20), iv(30, 40), iv(90, 100)]


def test_intersect_normalises_unsorted_overlapping_inputs() -> None:
    assert intersect([iv(5, 15), iv(0, 10)], [iv(12, 30), iv(3, 4)]) == [iv(3, 4), iv(12, 15)]


def test_intersect_validates_both_sides() -> None:
    with pytest.raises(IntervalError):
        intersect([iv(0, 1)], [{"start": "x"}])
    with pytest.raises(IntervalError):
        intersect("nope", [iv(0, 1)])  # type: ignore[arg-type]


# --- subtract --------------------------------------------------------------


def test_subtract_middle_splits() -> None:
    assert subtract([iv(0, 30)], [iv(10, 20)]) == [iv(0, 10), iv(20, 30)]


def test_subtract_edges_and_touching() -> None:
    assert subtract([iv(0, 30)], [iv(0, 10)]) == [iv(10, 30)]
    assert subtract([iv(0, 30)], [iv(20, 30)]) == [iv(0, 20)]
    assert subtract([iv(0, 30)], [iv(30, 40)]) == [iv(0, 30)]
    assert subtract([iv(10, 30)], [iv(0, 10)]) == [iv(10, 30)]


def test_subtract_everything() -> None:
    assert subtract([iv(10, 20)], [iv(0, 30)]) == []
    assert subtract([iv(10, 20)], [iv(10, 20)]) == []


def test_subtract_empty_inputs() -> None:
    assert subtract([], [iv(0, 10)]) == []
    assert subtract([iv(5, 10), iv(0, 6)], []) == [iv(0, 10)]


def test_subtract_removal_spanning_multiple_intervals() -> None:
    left = [iv(0, 10), iv(20, 30), iv(40, 50)]
    right = [iv(5, 45), iv(48, 49)]
    assert subtract(left, right) == [iv(0, 5), iv(45, 48), iv(49, 50)]


def test_subtract_many_holes() -> None:
    assert subtract([iv(0, 10)], [iv(1, 2), iv(3, 4), iv(6, 8)]) == [iv(0, 1), iv(2, 3), iv(4, 6), iv(8, 10)]


def test_subtract_and_intersect_partition_left() -> None:
    left = [iv(0, 17), iv(25, 60), iv(70, 71)]
    right = [iv(3, 9), iv(15, 30), iv(55, 80)]
    pieces = subtract(left, right) + intersect(left, right)
    assert merge(pieces) == merge(left)
    assert total_duration(pieces) == total_duration(left)


# --- gaps ------------------------------------------------------------------


def test_gaps_between_intervals() -> None:
    assert gaps([iv(40, 50), iv(0, 10), iv(5, 20)]) == [iv(20, 40)]


def test_gaps_none_for_touching_or_single() -> None:
    assert gaps([iv(0, 10), iv(10, 20)]) == []
    assert gaps([iv(0, 10)]) == []
    assert gaps([]) == []


def test_gaps_with_window() -> None:
    assert gaps([iv(10, 20), iv(30, 40)], window=iv(0, 50)) == [iv(0, 10), iv(20, 30), iv(40, 50)]
    assert gaps([iv(-10, 5), iv(45, 60)], window=iv(0, 50)) == [iv(5, 45)]
    assert gaps([], window=iv(0, 50)) == [iv(0, 50)]
    assert gaps([iv(0, 50)], window=iv(10, 20)) == []


def test_gaps_window_as_mapping() -> None:
    window = {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z"}
    assert gaps([iv(0, 30)], window=window) == [iv(30, 60)]


def test_gaps_rejects_bad_window() -> None:
    with pytest.raises(IntervalError):
        gaps([iv(0, 1)], window={"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T00:00:00Z"})
    with pytest.raises(IntervalError):
        gaps([iv(0, 1)], window=(at(0), at(1)))  # type: ignore[arg-type]


# --- total_duration --------------------------------------------------------


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([iv(0, 10), iv(5, 15), iv(20, 21)]) == timedelta(minutes=16)


def test_total_duration_empty_is_zero() -> None:
    assert total_duration([]) == timedelta(0)


def test_total_duration_exact_microseconds() -> None:
    interval = Interval(at(0), at(0) + timedelta(microseconds=3))
    assert total_duration([interval, interval]) == timedelta(microseconds=3)


# --- summarize -------------------------------------------------------------


def test_summarize_without_window() -> None:
    report = summarize([iv(30, 40), iv(0, 10), iv(5, 20)])
    assert report == IntervalReport(
        merged=(iv(0, 20), iv(30, 40)),
        gaps=(iv(20, 30),),
        covered=timedelta(minutes=30),
        gap_total=timedelta(minutes=10),
    )
    assert report.span == iv(0, 40)
    assert report.covered + report.gap_total == report.span.duration


def test_summarize_with_window_clips_coverage() -> None:
    report = summarize([iv(-10, 10), iv(20, 30), iv(45, 70)], window=iv(0, 50))
    assert report.merged == (iv(0, 10), iv(20, 30), iv(45, 50))
    assert report.gaps == (iv(10, 20), iv(30, 45))
    assert report.covered == timedelta(minutes=25)
    assert report.gap_total == timedelta(minutes=25)
    assert report.covered + report.gap_total == iv(0, 50).duration


def test_summarize_empty() -> None:
    report = summarize([])
    assert report == IntervalReport(merged=(), gaps=(), covered=timedelta(0), gap_total=timedelta(0))
    assert report.span is None


def test_summarize_empty_with_window() -> None:
    report = summarize([], window=iv(0, 60))
    assert report.merged == ()
    assert report.gaps == (iv(0, 60),)
    assert report.covered == timedelta(0)
    assert report.gap_total == timedelta(hours=1)


def test_summarize_is_deterministic() -> None:
    records = [iv(7, 9), iv(0, 3), iv(2, 5), iv(11, 12)]
    assert summarize(records) == summarize(list(reversed(records)))
