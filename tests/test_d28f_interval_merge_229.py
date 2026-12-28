from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28f_interval_merge_229 import (
    Interval,
    IntervalError,
    MergeReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    subtract,
    summarize,
    total_duration,
)

UTC = timezone.utc


def t(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(t(start), t(end))


# Interval construction


def test_interval_duration_and_ordering() -> None:
    assert iv(1, 3).duration == timedelta(hours=2)
    assert sorted([iv(2, 3), iv(1, 5), iv(1, 2)]) == [iv(1, 2), iv(1, 5), iv(2, 3)]


def test_interval_normalizes_zero_offset_tzinfo_to_utc() -> None:
    zero = timezone(timedelta(0), "Z0")
    interval = Interval(datetime(2026, 1, 1, 1, tzinfo=zero), t(2))
    assert interval.start.tzinfo is UTC
    assert interval == iv(1, 2)


def test_interval_accepts_one_microsecond_span() -> None:
    start = t(1)
    interval = Interval(start, start + timedelta(microseconds=1))
    assert interval.duration == timedelta(microseconds=1)


@pytest.mark.parametrize("start,end", [(t(2), t(2)), (t(3), t(2))])
def test_interval_rejects_empty_or_reversed(start: datetime, end: datetime) -> None:
    with pytest.raises(IntervalError, match="start must be before end"):
        Interval(start, end)


def test_interval_rejects_naive_datetime() -> None:
    with pytest.raises(IntervalError, match="timezone-aware"):
        Interval(datetime(2026, 1, 1, 1), t(2))


def test_interval_rejects_non_utc_offset() -> None:
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(IntervalError, match="must be in UTC"):
        Interval(t(1), datetime(2026, 1, 1, 5, tzinfo=plus_one))


@pytest.mark.parametrize("bad", ["2026-01-01T00:00:00Z", 0, None])
def test_interval_rejects_non_datetime(bad: object) -> None:
    with pytest.raises(IntervalError, match="must be a datetime"):
        Interval(bad, t(2))  # type: ignore[arg-type]


def test_interval_error_is_value_error() -> None:
    assert issubclass(IntervalError, ValueError)


# parse_interval


def test_parse_interval_from_iso_strings() -> None:
    record = {"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T02:30:00+00:00"}
    assert parse_interval(record) == Interval(t(1), t(2, 30))


def test_parse_interval_from_datetimes() -> None:
    assert parse_interval({"start": t(1), "end": t(2)}) == iv(1, 2)


@pytest.mark.parametrize(
    "record,message",
    [
        ({"start": "2026-01-01T01:00:00Z"}, "missing key"),
        ({}, "missing key"),
        ({"start": t(1), "end": t(2), "note": "x"}, "unexpected key"),
        ({"start": "yesterday", "end": t(2)}, "not an ISO 8601"),
        ({"start": "2026-01-01T01:00:00", "end": t(2)}, "timezone-aware"),
        ({"start": "2026-01-01T01:00:00+02:00", "end": t(5)}, "must be in UTC"),
        ({"start": 1, "end": t(2)}, "must be a datetime"),
        ({"start": t(2), "end": t(1)}, "start must be before end"),
    ],
)
def test_parse_interval_rejects_malformed_records(record: dict, message: str) -> None:
    with pytest.raises(IntervalError, match=message):
        parse_interval(record)


@pytest.mark.parametrize("record", [None, [t(1), t(2)], "start,end"])
def test_parse_interval_rejects_non_mapping(record: object) -> None:
    with pytest.raises(IntervalError, match="must be a mapping"):
        parse_interval(record)  # type: ignore[arg-type]


# merge


def test_merge_empty() -> None:
    assert merge([]) == ()


def test_merge_overlapping_adjacent_and_contained() -> None:
    result = merge([iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 10), iv(8, 9)])
    assert result == (iv(1, 6), iv(8, 10))


def test_merge_keeps_disjoint_and_sorts() -> None:
    assert merge([iv(7, 8), iv(1, 2), iv(4, 5)]) == (iv(1, 2), iv(4, 5), iv(7, 8))


def test_merge_is_independent_of_input_order() -> None:
    items = [iv(3, 5), iv(1, 2), iv(2, 3), iv(9, 11), iv(10, 12)]
    assert merge(items) == merge(reversed(items)) == (iv(1, 5), iv(9, 12))


def test_merge_accepts_generator() -> None:
    assert merge(iv(h, h + 1) for h in range(3)) == (iv(0, 3),)


def test_merge_microsecond_gap_is_preserved() -> None:
    a = Interval(t(1), t(2))
    b = Interval(t(2) + timedelta(microseconds=1), t(3))
    assert merge([a, b]) == (a, b)


@pytest.mark.parametrize("bad", [[iv(1, 2), (t(3), t(4))], [None]])
def test_merge_rejects_non_interval_items(bad: list) -> None:
    with pytest.raises(IntervalError, match=r"intervals\[\d\] must be an Interval"):
        merge(bad)


@pytest.mark.parametrize("bad", ["abc", b"abc", {"start": t(1), "end": t(2)}])
def test_merge_rejects_string_and_mapping_inputs(bad: object) -> None:
    with pytest.raises(IntervalError, match="iterable of Interval"):
        merge(bad)  # type: ignore[arg-type]


# gaps


def test_gaps_between_merged_intervals() -> None:
    assert gaps([iv(6, 7), iv(1, 2), iv(2, 3), iv(4, 5)]) == (iv(3, 4), iv(5, 6))


def test_gaps_empty_and_single() -> None:
    assert gaps([]) == ()
    assert gaps([iv(1, 2)]) == ()


def test_gaps_adjacent_intervals_have_no_gap() -> None:
    assert gaps([iv(1, 2), iv(2, 3)]) == ()


def test_gaps_within_window_includes_edges() -> None:
    assert gaps([iv(2, 3), iv(5, 6)], within=iv(0, 8)) == (
        iv(0, 2),
        iv(3, 5),
        iv(6, 8),
    )


def test_gaps_within_window_clips_outside_intervals() -> None:
    assert gaps([iv(0, 3), iv(5, 10)], within=iv(2, 7)) == (iv(3, 5),)


def test_gaps_within_window_with_no_intervals_is_whole_window() -> None:
    assert gaps([], within=iv(1, 4)) == (iv(1, 4),)


def test_gaps_within_fully_covered_window_is_empty() -> None:
    assert gaps([iv(0, 10)], within=iv(2, 4)) == ()


def test_gaps_rejects_bad_window() -> None:
    with pytest.raises(IntervalError, match="within must be an Interval"):
        gaps([iv(1, 2)], within=(t(0), t(3)))  # type: ignore[arg-type]


# intersect


def test_intersect_basic() -> None:
    left = [iv(1, 4), iv(6, 9)]
    right = [iv(3, 7), iv(8, 12)]
    assert intersect(left, right) == (iv(3, 4), iv(6, 7), iv(8, 9))


def test_intersect_is_symmetric() -> None:
    left = [iv(1, 4), iv(6, 9)]
    right = [iv(3, 7), iv(8, 12)]
    assert intersect(left, right) == intersect(right, left)


def test_intersect_touching_intervals_is_empty() -> None:
    assert intersect([iv(1, 2)], [iv(2, 3)]) == ()


def test_intersect_with_empty() -> None:
    assert intersect([], [iv(1, 2)]) == ()
    assert intersect([iv(1, 2)], []) == ()


def test_intersect_contained_and_unsorted_inputs() -> None:
    assert intersect([iv(0, 10)], [iv(7, 8), iv(2, 3), iv(2, 4)]) == (
        iv(2, 4),
        iv(7, 8),
    )


def test_intersect_rejects_bad_items() -> None:
    with pytest.raises(IntervalError):
        intersect([iv(1, 2)], ["x"])  # type: ignore[list-item]


# subtract


def test_subtract_splits_and_trims() -> None:
    assert subtract([iv(0, 10)], [iv(2, 3), iv(5, 7)]) == (
        iv(0, 2),
        iv(3, 5),
        iv(7, 10),
    )


def test_subtract_across_multiple_base_intervals() -> None:
    base = [iv(0, 4), iv(6, 10)]
    removed = [iv(3, 7), iv(9, 12)]
    assert subtract(base, removed) == (iv(0, 3), iv(7, 9))


def test_subtract_touching_removal_leaves_base_intact() -> None:
    assert subtract([iv(2, 4)], [iv(0, 2), iv(4, 6)]) == (iv(2, 4),)


def test_subtract_everything() -> None:
    assert subtract([iv(2, 4)], [iv(0, 10)]) == ()


def test_subtract_empty_inputs() -> None:
    assert subtract([], [iv(1, 2)]) == ()
    assert subtract([iv(1, 2), iv(2, 3)], []) == (iv(1, 3),)


def test_subtract_overlapping_removals() -> None:
    assert subtract([iv(0, 10)], [iv(5, 8), iv(1, 6)]) == (iv(0, 1), iv(8, 10))


def test_subtract_and_intersect_partition_base() -> None:
    base = [iv(0, 5), iv(7, 12)]
    other = [iv(3, 8), iv(10, 11)]
    kept = subtract(base, other)
    shared = intersect(base, other)
    assert merge(kept + shared) == merge(base)
    assert intersect(kept, shared) == ()


# totals and summary


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]) == timedelta(hours=4)


def test_total_duration_empty_is_zero() -> None:
    assert total_duration([]) == timedelta(0)


def test_total_duration_is_exact_to_the_microsecond() -> None:
    start = t(0)
    items = [
        Interval(start, start + timedelta(microseconds=1)),
        Interval(start + timedelta(seconds=1), start + timedelta(seconds=1, microseconds=2)),
    ]
    assert total_duration(items) == timedelta(microseconds=3)


def test_summarize_reports_merged_gaps_and_totals() -> None:
    report = summarize([iv(5, 6), iv(1, 2), iv(2, 3), iv(9, 10)])
    assert report == MergeReport(
        merged=(iv(1, 3), iv(5, 6), iv(9, 10)),
        gaps=(iv(3, 5), iv(6, 9)),
        total=timedelta(hours=4),
        gap_total=timedelta(hours=5),
    )


def test_summarize_empty() -> None:
    assert summarize([]) == MergeReport(
        merged=(), gaps=(), total=timedelta(0), gap_total=timedelta(0)
    )


def test_summarize_span_equals_total_plus_gaps() -> None:
    report = summarize([iv(0, 2), iv(3, 4), iv(7, 9), iv(1, 3)])
    span = report.merged[-1].end - report.merged[0].start
    assert report.total + report.gap_total == span


def test_results_are_immutable() -> None:
    interval = iv(1, 2)
    with pytest.raises(AttributeError):
        interval.start = t(0)  # type: ignore[misc]
