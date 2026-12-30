from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d30b_interval_merge_049 import (
    Interval,
    IntervalError,
    MergeReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    merge_report,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


# --- Interval -----------------------------------------------------------------


def test_interval_duration_and_frozen():
    interval = iv(9, 11)
    assert interval.duration == timedelta(hours=2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        interval.start = ts(8)  # type: ignore[misc]


def test_interval_normalizes_zero_offset_timezone_to_utc():
    zero = timezone(timedelta(0), "Z0")
    interval = Interval(datetime(2024, 1, 1, 9, tzinfo=zero), datetime(2024, 1, 1, 10, tzinfo=zero))
    assert interval.start.tzinfo is timezone.utc
    assert interval == iv(9, 10)


def test_interval_minimal_one_microsecond_is_valid():
    interval = Interval(ts(9), ts(9) + timedelta(microseconds=1))
    assert interval.duration == timedelta(microseconds=1)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (ts(9), ts(9)),
        (ts(10), ts(9)),
        (datetime(2024, 1, 1, 9), ts(10)),
        (ts(9), datetime(2024, 1, 1, 10)),
        (datetime(2024, 1, 1, 9, tzinfo=timezone(timedelta(hours=2))), ts(10)),
        (ts(9), datetime(2024, 1, 1, 10, tzinfo=timezone(timedelta(minutes=-30)))),
        ("2024-01-01T09:00:00Z", ts(10)),
        (ts(9), None),
        (True, ts(10)),
        (1704099600, ts(10)),
    ],
)
def test_interval_rejects_invalid_bounds(start, end):
    with pytest.raises(IntervalError):
        Interval(start, end)


# --- parse_timestamp ----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-01-01T09:30:00Z", datetime(2024, 1, 1, 9, 30, tzinfo=timezone.utc)),
        ("2024-01-01T09:30:00+00:00", datetime(2024, 1, 1, 9, 30, tzinfo=timezone.utc)),
        ("2024-02-29T23:59:59.5Z", datetime(2024, 2, 29, 23, 59, 59, 500000, tzinfo=timezone.utc)),
        ("0001-01-01T00:00:00Z", datetime(1, 1, 1, tzinfo=timezone.utc)),
        ("9999-12-31T23:59:59.999999Z", datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)),
    ],
)
def test_parse_timestamp_valid(text, expected):
    assert parse_timestamp(text) == expected
    assert parse_timestamp(text).tzinfo is timezone.utc


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2024-01-01T09:30:00",
        "2024-01-01T09:30:00Z\n",
        " 2024-01-01T09:30:00Z",
        "2024-01-01 09:30:00Z",
        "2024-01-01T09:30Z",
        "2024-1-01T09:30:00Z",
        "2024-01-01T09:30:00+02:00",
        "2024-01-01T09:30:00-00:00",
        "2024-01-01T09:30:00.Z",
        "2024-01-01T09:30:00.1234567Z",
        "2024-01-01t09:30:00z",
        "2024-13-01T00:00:00Z",
        "2024-00-01T00:00:00Z",
        "2023-02-29T00:00:00Z",
        "2024-01-32T00:00:00Z",
        "2024-01-01T24:00:00Z",
        "2024-01-01T00:60:00Z",
        "2024-01-01T00:00:60Z",
        "0000-01-01T00:00:00Z",
        "２０２４-01-01T00:00:00Z",
    ],
)
def test_parse_timestamp_rejects_malformed(text):
    with pytest.raises(IntervalError):
        parse_timestamp(text)


@pytest.mark.parametrize("value", [None, 1704099600, b"2024-01-01T00:00:00Z", ts(9)])
def test_parse_timestamp_rejects_non_strings(value):
    with pytest.raises(IntervalError):
        parse_timestamp(value)


# --- parse_interval / parse_intervals -----------------------------------------


def test_parse_interval_accepts_mapping_pair_and_interval():
    expected = iv(9, 10)
    assert parse_interval({"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00Z"}) == expected
    assert parse_interval(("2024-01-01T09:00:00Z", ts(10))) == expected
    assert parse_interval([ts(9), "2024-01-01T10:00:00+00:00"]) == expected
    assert parse_interval(expected) is expected


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"start": "2024-01-01T09:00:00Z"},
        {"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00Z", "extra": 1},
        {"begin": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00Z"},
        {"start": "2024-01-01T10:00:00Z", "end": "2024-01-01T09:00:00Z"},
        {"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T09:00:00Z"},
        {"start": "2024-01-01T09:00:00Z", "end": None},
        (),
        ("2024-01-01T09:00:00Z",),
        ("2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z", "2024-01-01T11:00:00Z"),
        ("2024-01-01T09:00:00Z", "not a time"),
        "2024-01-01T09:00:00Z/2024-01-01T10:00:00Z",
        None,
        42,
        {"2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z"},
    ],
)
def test_parse_interval_rejects_malformed_records(record):
    with pytest.raises(IntervalError):
        parse_interval(record)


def test_parse_intervals_preserves_order_and_reports_bad_index():
    records = [("2024-01-01T11:00:00Z", "2024-01-01T12:00:00Z"), (ts(9), ts(10))]
    assert parse_intervals(records) == [iv(11, 12), iv(9, 10)]
    assert parse_intervals([]) == []
    with pytest.raises(IntervalError, match=r"^record 1: "):
        parse_intervals([(ts(9), ts(10)), (ts(10), ts(9))])


@pytest.mark.parametrize("records", [None, "abc", {"start": "x", "end": "y"}, 5])
def test_parse_intervals_rejects_non_iterables(records):
    with pytest.raises(IntervalError):
        parse_intervals(records)


# --- merge_intervals ----------------------------------------------------------


def test_merge_empty():
    assert merge_intervals([]) == []
    assert merge_intervals(iter(())) == []


def test_merge_overlapping_touching_and_disjoint_sorted_output():
    intervals = [iv(13, 14), iv(9, 10), iv(10, 11), iv(9, 10), iv(10, 12), iv(15, 16)]
    assert merge_intervals(intervals) == [iv(9, 12), iv(13, 14), iv(15, 16)]


def test_merge_contained_and_duplicates():
    assert merge_intervals([iv(8, 18), iv(9, 10), iv(8, 18)]) == [iv(8, 18)]


def test_merge_microsecond_gap_is_kept():
    a = Interval(ts(9), ts(10))
    b = Interval(ts(10) + timedelta(microseconds=1), ts(11))
    assert merge_intervals([b, a]) == [a, b]


def test_merge_is_deterministic_for_any_input_order():
    intervals = [iv(1, 3), iv(2, 5), iv(7, 8), iv(6, 7), iv(10, 12)]
    expected = merge_intervals(intervals)
    assert merge_intervals(reversed(intervals)) == expected
    assert merge_intervals(sorted(intervals, key=lambda i: i.end, reverse=True)) == expected
    assert expected == [iv(1, 5), iv(6, 8), iv(10, 12)]


def test_merge_does_not_mutate_input():
    intervals = [iv(10, 11), iv(9, 10)]
    merge_intervals(intervals)
    assert intervals == [iv(10, 11), iv(9, 10)]


@pytest.mark.parametrize(
    "value",
    [None, "abc", {"start": ts(9), "end": ts(10)}, [iv(9, 10), (ts(10), ts(11))], [None]],
)
def test_merge_rejects_non_interval_input(value):
    with pytest.raises(IntervalError):
        merge_intervals(value)


# --- intersect_intervals ------------------------------------------------------


def test_intersect_basic_and_multi_segment():
    left = [iv(8, 12), iv(14, 18)]
    right = [iv(10, 15), iv(17, 20)]
    assert intersect_intervals(left, right) == [iv(10, 12), iv(14, 15), iv(17, 18)]
    assert intersect_intervals(right, left) == [iv(10, 12), iv(14, 15), iv(17, 18)]


def test_intersect_touching_intervals_is_empty():
    assert intersect_intervals([iv(9, 10)], [iv(10, 11)]) == []


def test_intersect_empty_sides():
    assert intersect_intervals([], [iv(9, 10)]) == []
    assert intersect_intervals([iv(9, 10)], []) == []
    assert intersect_intervals([], []) == []


def test_intersect_merges_unsorted_overlapping_inputs():
    assert intersect_intervals([iv(11, 13), iv(9, 12)], [iv(10, 11), iv(10, 14)]) == [iv(10, 13)]


def test_intersect_rejects_bad_input():
    with pytest.raises(IntervalError, match="left"):
        intersect_intervals([1], [iv(9, 10)])
    with pytest.raises(IntervalError, match="right"):
        intersect_intervals([iv(9, 10)], "x")


# --- subtract_intervals -------------------------------------------------------


def test_subtract_splits_and_trims():
    base = [iv(8, 18)]
    removed = [iv(7, 9), iv(12, 13), iv(17, 20)]
    assert subtract_intervals(base, removed) == [iv(9, 12), iv(13, 17)]


def test_subtract_across_multiple_base_intervals():
    base = [iv(1, 4), iv(6, 10)]
    removed = [iv(3, 7), iv(8, 9)]
    assert subtract_intervals(base, removed) == [iv(1, 3), iv(7, 8), iv(9, 10)]


def test_subtract_touching_removal_has_no_effect():
    assert subtract_intervals([iv(9, 10)], [iv(8, 9), iv(10, 11)]) == [iv(9, 10)]


def test_subtract_full_cover_and_empty_inputs():
    assert subtract_intervals([iv(9, 10)], [iv(8, 11)]) == []
    assert subtract_intervals([iv(9, 10)], [iv(9, 10)]) == []
    assert subtract_intervals([], [iv(9, 10)]) == []
    assert subtract_intervals([iv(10, 11), iv(9, 10)], []) == [iv(9, 11)]


def test_subtract_rejects_bad_input():
    with pytest.raises(IntervalError, match="base"):
        subtract_intervals(None, [])
    with pytest.raises(IntervalError, match="removed"):
        subtract_intervals([iv(9, 10)], [(ts(9), ts(10))])


# --- find_gaps / total_duration / merge_report --------------------------------


def test_find_gaps_between_intervals_only():
    intervals = [iv(13, 14), iv(9, 10), iv(10, 11), iv(15, 18)]
    assert find_gaps(intervals) == [iv(11, 13), iv(14, 15)]
    assert find_gaps([]) == []
    assert find_gaps([iv(9, 10)]) == []


def test_find_gaps_within_window_includes_edges():
    window = iv(8, 20)
    assert find_gaps([iv(9, 10), iv(12, 21)], window) == [iv(8, 9), iv(10, 12)]
    assert find_gaps([], window) == [window]
    assert find_gaps([iv(7, 21)], window) == []
    assert find_gaps([iv(1, 2)], window) == [window]


def test_find_gaps_rejects_bad_window():
    with pytest.raises(IntervalError):
        find_gaps([iv(9, 10)], (ts(8), ts(11)))  # type: ignore[arg-type]


def test_total_duration_counts_overlaps_once():
    assert total_duration([]) == timedelta(0)
    assert total_duration([iv(9, 12), iv(10, 11), iv(11, 13), iv(15, 16)]) == timedelta(hours=5)
    micro = Interval(ts(9), ts(9) + timedelta(microseconds=1))
    assert total_duration([micro]) == timedelta(microseconds=1)


def test_merge_report_without_window():
    report = merge_report([iv(13, 14), iv(9, 11), iv(10, 12)])
    assert report == MergeReport(
        merged=(iv(9, 12), iv(13, 14)),
        gaps=(iv(12, 13),),
        covered=timedelta(hours=4),
        gap_total=timedelta(hours=1),
    )


def test_merge_report_with_window_clips_coverage():
    report = merge_report([iv(6, 9), iv(11, 12), iv(17, 22)], within=iv(8, 18))
    assert report.merged == (iv(8, 9), iv(11, 12), iv(17, 18))
    assert report.gaps == (iv(9, 11), iv(12, 17))
    assert report.covered == timedelta(hours=3)
    assert report.gap_total == timedelta(hours=7)
    assert report.covered + report.gap_total == iv(8, 18).duration


def test_merge_report_empty():
    assert merge_report([]) == MergeReport((), (), timedelta(0), timedelta(0))
    window = iv(8, 9)
    assert merge_report([], within=window) == MergeReport((), (window,), timedelta(0), timedelta(hours=1))


def test_merge_report_rejects_bad_window():
    with pytest.raises(IntervalError):
        merge_report([iv(9, 10)], within="2024-01-01T08:00:00Z")  # type: ignore[arg-type]
