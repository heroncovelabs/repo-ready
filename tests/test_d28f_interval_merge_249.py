"""Unit tests for repo_ready.d28f_interval_merge_249."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28f_interval_merge_249 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


def spans(intervals: list[Interval]) -> list[tuple[int, int]]:
    """Express intervals as (start_minutes, end_minutes) from BASE for compact asserts."""
    out = []
    for item in intervals:
        start = int((item.start - BASE).total_seconds() // 60)
        end = int((item.end - BASE).total_seconds() // 60)
        out.append((start, end))
    return out


def m(a: int, b: int) -> Interval:
    return Interval(BASE + timedelta(minutes=a), BASE + timedelta(minutes=b))


# --- Interval construction -------------------------------------------------


def test_interval_basic_fields_and_duration() -> None:
    item = iv(1, 3)
    assert item.start == at(1)
    assert item.end == at(3)
    assert item.duration == timedelta(hours=2)


def test_interval_is_frozen() -> None:
    item = iv(0, 1)
    with pytest.raises(AttributeError):
        item.start = at(5)  # type: ignore[misc]


def test_interval_normalises_zero_offset_timezone() -> None:
    tz = timezone(timedelta(0), "GMT0")
    item = Interval(datetime(2026, 1, 1, tzinfo=tz), datetime(2026, 1, 1, 1, tzinfo=tz))
    assert item.start.tzinfo == UTC
    assert item.end.tzinfo == UTC


def test_interval_converts_zero_offset_equal_instants() -> None:
    item = Interval(datetime(2026, 1, 1, 0, tzinfo=UTC), datetime(2026, 1, 1, 2, tzinfo=UTC))
    assert item == iv(0, 2)


def test_interval_rejects_naive_start() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        Interval(datetime(2026, 1, 1), at(1))


def test_interval_rejects_naive_end() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        Interval(at(0), datetime(2026, 1, 1, 1))


def test_interval_rejects_non_utc_offset() -> None:
    plus_one = timezone(timedelta(hours=1))
    with pytest.raises(ValueError, match="must be in UTC"):
        Interval(datetime(2026, 1, 1, tzinfo=plus_one), at(3))


def test_interval_rejects_non_utc_end() -> None:
    minus_five = timezone(timedelta(hours=-5))
    with pytest.raises(ValueError, match="end must be in UTC"):
        Interval(at(0), datetime(2026, 1, 1, tzinfo=minus_five))


@pytest.mark.parametrize("start,end", [(1, 1), (3, 1)])
def test_interval_rejects_empty_or_reversed(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="start must be before end"):
        Interval(at(start), at(end))


@pytest.mark.parametrize("bad", ["2026-01-01", 0, None, 1.5])
def test_interval_rejects_non_datetime_bounds(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a datetime"):
        Interval(bad, at(1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="end must be a datetime"):
        Interval(at(0), bad)  # type: ignore[arg-type]


def test_interval_accepts_one_microsecond() -> None:
    start = BASE
    end = BASE + timedelta(microseconds=1)
    assert Interval(start, end).duration == timedelta(microseconds=1)


# --- merge_intervals -------------------------------------------------------


def test_merge_empty_input() -> None:
    assert merge_intervals([]) == []


def test_merge_single_interval() -> None:
    assert merge_intervals([iv(1, 2)]) == [iv(1, 2)]


def test_merge_accepts_generator() -> None:
    assert merge_intervals(x for x in [iv(0, 1), iv(1, 2)]) == [iv(0, 2)]


def test_merge_disjoint_sorted_output() -> None:
    assert spans(merge_intervals([iv(5, 6), iv(1, 2)])) == [(60, 120), (300, 360)]


def test_merge_overlapping() -> None:
    assert merge_intervals([iv(0, 3), iv(2, 5)]) == [iv(0, 5)]


def test_merge_touching_half_open_intervals_combine() -> None:
    assert merge_intervals([iv(0, 1), iv(1, 2)]) == [iv(0, 2)]


def test_merge_contained_interval() -> None:
    assert merge_intervals([iv(0, 10), iv(2, 3)]) == [iv(0, 10)]


def test_merge_identical_duplicates() -> None:
    assert merge_intervals([iv(0, 1), iv(0, 1), iv(0, 1)]) == [iv(0, 1)]


def test_merge_one_microsecond_gap_stays_separate() -> None:
    a = Interval(BASE, BASE + timedelta(seconds=1))
    b = Interval(BASE + timedelta(seconds=1, microseconds=1), BASE + timedelta(seconds=2))
    assert merge_intervals([a, b]) == [a, b]


def test_merge_is_deterministic_regardless_of_input_order() -> None:
    items = [iv(4, 6), iv(0, 2), iv(1, 3), iv(8, 9)]
    assert merge_intervals(items) == merge_intervals(list(reversed(items)))
    assert spans(merge_intervals(items)) == [(0, 180), (240, 360), (480, 540)]


def test_merge_rejects_non_iterable() -> None:
    with pytest.raises(TypeError):
        merge_intervals(5)  # type: ignore[arg-type]


def test_merge_rejects_single_interval_not_wrapped() -> None:
    with pytest.raises(TypeError, match="not a single Interval"):
        merge_intervals(iv(0, 1))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [(at(0), at(1)), None, "x"])
def test_merge_rejects_malformed_records(bad: object) -> None:
    with pytest.raises(TypeError, match=r"intervals\[1\] must be an Interval"):
        merge_intervals([iv(0, 1), bad])  # type: ignore[list-item]


# --- intersect_intervals ---------------------------------------------------


def test_intersect_with_empty_is_empty() -> None:
    assert intersect_intervals([], [iv(0, 1)]) == []
    assert intersect_intervals([iv(0, 1)], []) == []
    assert intersect_intervals([], []) == []


def test_intersect_partial_overlap() -> None:
    assert intersect_intervals([iv(0, 4)], [iv(2, 6)]) == [iv(2, 4)]


def test_intersect_touching_is_empty() -> None:
    assert intersect_intervals([iv(0, 1)], [iv(1, 2)]) == []


def test_intersect_contained() -> None:
    assert intersect_intervals([iv(0, 10)], [iv(2, 3)]) == [iv(2, 3)]


def test_intersect_multiple_pieces() -> None:
    a = [iv(0, 3), iv(5, 9)]
    b = [iv(2, 6), iv(8, 10)]
    assert intersect_intervals(a, b) == [iv(2, 3), iv(5, 6), iv(8, 9)]


def test_intersect_is_symmetric() -> None:
    a = [iv(0, 3), iv(5, 9)]
    b = [iv(2, 6), iv(8, 10)]
    assert intersect_intervals(a, b) == intersect_intervals(b, a)


def test_intersect_rejects_malformed_record() -> None:
    with pytest.raises(TypeError):
        intersect_intervals([iv(0, 1), "bad"], [iv(0, 1)])  # type: ignore[list-item]


# --- subtract_intervals ----------------------------------------------------


def test_subtract_empty_minuend() -> None:
    assert subtract_intervals([], [iv(0, 1)]) == []


def test_subtract_empty_subtrahend_returns_merged_minuend() -> None:
    assert subtract_intervals([iv(0, 1), iv(1, 2)], []) == [iv(0, 2)]


def test_subtract_disjoint_keeps_everything() -> None:
    assert subtract_intervals([iv(0, 1)], [iv(5, 6)]) == [iv(0, 1)]


def test_subtract_touching_keeps_everything() -> None:
    assert subtract_intervals([iv(0, 2)], [iv(2, 3)]) == [iv(0, 2)]


def test_subtract_middle_splits_in_two() -> None:
    assert subtract_intervals([iv(0, 10)], [iv(3, 5)]) == [iv(0, 3), iv(5, 10)]


def test_subtract_covering_removes_all() -> None:
    assert subtract_intervals([iv(2, 4)], [iv(0, 10)]) == []


def test_subtract_exact_match_removes_all() -> None:
    assert subtract_intervals([iv(2, 4)], [iv(2, 4)]) == []


def test_subtract_prefix_and_suffix() -> None:
    assert subtract_intervals([iv(0, 10)], [iv(0, 2), iv(8, 10)]) == [iv(2, 8)]


def test_subtract_multiple_holes() -> None:
    result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(7, 8)])
    assert result == [iv(0, 1), iv(2, 4), iv(5, 7), iv(8, 10)]


def test_subtract_multiple_minuend_intervals() -> None:
    result = subtract_intervals([iv(0, 3), iv(5, 9)], [iv(2, 6)])
    assert result == [iv(0, 2), iv(6, 9)]


def test_subtract_hole_overlapping_edges() -> None:
    assert subtract_intervals([iv(2, 5)], [iv(0, 3)]) == [iv(3, 5)]
    assert subtract_intervals([iv(2, 5)], [iv(4, 9)]) == [iv(2, 4)]


def test_subtract_rejects_malformed_subtrahend() -> None:
    with pytest.raises(TypeError):
        subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]


# --- find_gaps -------------------------------------------------------------


def test_gaps_empty_input_without_window() -> None:
    assert find_gaps([]) == []


def test_gaps_single_interval_has_no_internal_gap() -> None:
    assert find_gaps([iv(0, 1)]) == []


def test_gaps_between_consecutive_intervals() -> None:
    assert find_gaps([iv(0, 1), iv(3, 4), iv(6, 7)]) == [iv(1, 3), iv(4, 6)]


def test_gaps_ignore_overlaps_and_touching() -> None:
    assert find_gaps([iv(0, 2), iv(1, 3), iv(3, 4)]) == []


def test_gaps_exact_one_microsecond() -> None:
    a = Interval(BASE, BASE + timedelta(seconds=1))
    b = Interval(BASE + timedelta(seconds=1, microseconds=1), BASE + timedelta(seconds=2))
    gap = find_gaps([a, b])
    assert gap == [Interval(a.end, b.start)]
    assert gap[0].duration == timedelta(microseconds=1)


def test_gaps_within_window_include_leading_and_trailing() -> None:
    assert find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8)) == [
        iv(0, 2),
        iv(3, 5),
        iv(6, 8),
    ]


def test_gaps_within_window_empty_input_is_whole_window() -> None:
    assert find_gaps([], window=iv(0, 4)) == [iv(0, 4)]


def test_gaps_within_window_fully_covered_is_empty() -> None:
    assert find_gaps([iv(0, 10)], window=iv(2, 4)) == []


def test_gaps_window_disjoint_from_intervals() -> None:
    assert find_gaps([iv(0, 1)], window=iv(5, 6)) == [iv(5, 6)]


def test_gaps_rejects_non_interval_window() -> None:
    with pytest.raises(TypeError, match="window must be an Interval"):
        find_gaps([iv(0, 1)], window=(at(0), at(1)))  # type: ignore[arg-type]


def test_gaps_rejects_malformed_record() -> None:
    with pytest.raises(TypeError):
        find_gaps([iv(0, 1), 3])  # type: ignore[list-item]


# --- total_duration --------------------------------------------------------


def test_total_duration_empty_is_zero() -> None:
    assert total_duration([]) == timedelta(0)


def test_total_duration_counts_overlaps_once() -> None:
    assert total_duration([iv(0, 3), iv(2, 5)]) == timedelta(hours=5)


def test_total_duration_sums_disjoint() -> None:
    assert total_duration([iv(0, 1), iv(4, 6)]) == timedelta(hours=3)


def test_total_duration_touching_intervals() -> None:
    assert total_duration([iv(0, 1), iv(1, 2)]) == timedelta(hours=2)


def test_total_duration_microseconds() -> None:
    a = Interval(BASE, BASE + timedelta(microseconds=1))
    b = Interval(BASE, BASE + timedelta(microseconds=2))
    assert total_duration([a, b]) == timedelta(microseconds=2)


def test_total_duration_rejects_malformed_record() -> None:
    with pytest.raises(TypeError):
        total_duration([None])  # type: ignore[list-item]


# --- Cross-function invariants --------------------------------------------


def test_subtract_then_intersect_partitions_minuend() -> None:
    a = [m(0, 90), m(120, 300)]
    b = [m(30, 150), m(400, 500)]
    inside = intersect_intervals(a, b)
    outside = subtract_intervals(a, b)
    assert total_duration(inside) + total_duration(outside) == total_duration(a)


def test_gaps_and_merged_cover_window() -> None:
    items = [m(10, 20), m(15, 40), m(60, 70)]
    window = m(0, 100)
    covered = total_duration(merge_intervals(items) + find_gaps(items, window))
    assert covered == window.duration
