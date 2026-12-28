from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28f_interval_merge_169 import (
    Interval,
    IntervalError,
    MergeResult,
    coerce_interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def t(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(t(start), t(end))


# Interval construction and validation


def test_interval_duration_and_membership_is_half_open():
    interval = iv(1, 3)
    assert interval.duration == timedelta(hours=2)
    assert interval.contains(t(1))
    assert interval.contains(t(2, 59))
    assert not interval.contains(t(3))


def test_interval_normalises_offsets_to_utc():
    plus_two = timezone(timedelta(hours=2))
    interval = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), t(4))
    assert interval.start == t(1)
    assert interval.start.tzinfo is UTC


def test_interval_accepts_iso_strings_with_z_suffix():
    interval = Interval("2026-01-01T01:00:00Z", "2026-01-01T02:00:00+00:00")
    assert interval == iv(1, 2)


def test_interval_overlaps_excludes_touching_neighbours():
    assert iv(1, 3).overlaps(iv(2, 4))
    assert not iv(1, 2).overlaps(iv(2, 3))


@pytest.mark.parametrize("start, end", [(t(2), t(2)), (t(3), t(2))])
def test_interval_rejects_empty_or_reversed(start, end):
    with pytest.raises(IntervalError, match="start must be before end"):
        Interval(start, end)


def test_interval_rejects_naive_datetime():
    with pytest.raises(IntervalError, match="timezone-aware"):
        Interval(datetime(2026, 1, 1, 1), t(2))


def test_interval_rejects_naive_iso_string():
    with pytest.raises(IntervalError, match="end: timestamp must be timezone-aware"):
        Interval(t(1), "2026-01-01T02:00:00")


@pytest.mark.parametrize("bad", ["not-a-date", "", 1735689600, None, 1.5])
def test_interval_rejects_non_timestamps(bad):
    with pytest.raises(IntervalError, match="start"):
        Interval(bad, t(2))


def test_contains_rejects_naive_moment():
    with pytest.raises(IntervalError, match="moment"):
        iv(1, 2).contains(datetime(2026, 1, 1, 1))


def test_interval_error_is_value_error():
    assert issubclass(IntervalError, ValueError)


# Record coercion


def test_coerce_interval_accepts_supported_shapes():
    expected = iv(1, 2)
    assert coerce_interval(expected) is expected
    assert coerce_interval((t(1), t(2))) == expected
    assert coerce_interval([t(1), t(2)]) == expected
    assert coerce_interval({"start": t(1), "end": t(2)}) == expected


def test_coerce_interval_reports_missing_keys():
    with pytest.raises(IntervalError, match="missing key\\(s\\): end"):
        coerce_interval({"start": t(1)})


@pytest.mark.parametrize("record", [(t(1),), (t(1), t(2), t(3)), []])
def test_coerce_interval_rejects_wrong_arity(record):
    with pytest.raises(IntervalError, match="must have 2 items"):
        coerce_interval(record)


@pytest.mark.parametrize("record", [None, "2026-01-01", 42, {t(1), t(2)}])
def test_coerce_interval_rejects_unsupported_types(record):
    with pytest.raises(IntervalError, match="unsupported interval record type"):
        coerce_interval(record)


# Merging


def test_merge_empty_input():
    result = merge_intervals([])
    assert result == MergeResult(merged=(), gaps=(), total=timedelta())
    assert result.span is None
    assert result.gap_total == timedelta()


def test_merge_single_interval():
    result = merge_intervals([iv(1, 2)])
    assert result.merged == (iv(1, 2),)
    assert result.gaps == ()
    assert result.total == timedelta(hours=1)


def test_merge_overlapping_touching_and_nested():
    result = merge_intervals([iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 10), iv(8, 9)])
    assert result.merged == (iv(1, 6), iv(8, 10))
    assert result.gaps == (iv(6, 8),)
    assert result.total == timedelta(hours=7)
    assert result.gap_total == timedelta(hours=2)
    assert result.span == iv(1, 10)


def test_merge_reports_exact_gaps_between_runs():
    result = merge_intervals([(t(1), t(1, 30)), (t(1, 45), t(2)), (t(3), t(4))])
    assert result.gaps == (Interval(t(1, 30), t(1, 45)), iv(2, 3))
    assert result.total == timedelta(minutes=105)


def test_merge_counts_duplicates_once():
    assert merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)]).merged == (iv(1, 2),)


def test_merge_is_order_independent():
    records = [iv(7, 9), iv(1, 2), iv(3, 5), iv(4, 6), iv(2, 3)]
    expected = merge_intervals(records)
    assert merge_intervals(list(reversed(records))) == expected
    assert merge_intervals(sorted(records, key=lambda i: i.end)) == expected
    assert expected.merged == (iv(1, 6), iv(7, 9))


def test_merge_accepts_generators_and_mixed_records():
    records = (r for r in [iv(1, 2), (t(2), t(3)), {"start": "2026-01-01T04:00:00Z", "end": t(5)}])
    result = merge_intervals(records)
    assert result.merged == (iv(1, 3), iv(4, 5))


def test_merge_handles_microsecond_boundaries():
    a = Interval(t(1), t(1) + timedelta(microseconds=1))
    b = Interval(t(1) + timedelta(microseconds=2), t(2))
    result = merge_intervals([a, b])
    assert result.gaps == (Interval(a.end, b.start),)
    assert result.gaps[0].duration == timedelta(microseconds=1)


def test_merge_handles_extreme_datetimes():
    low = datetime.min.replace(tzinfo=UTC)
    high = datetime.max.replace(tzinfo=UTC)
    result = merge_intervals([Interval(low, t(0)), Interval(t(0), high)])
    assert result.merged == (Interval(low, high),)
    assert result.total == high - low


def test_merge_identifies_index_of_malformed_record():
    with pytest.raises(IntervalError, match=r"interval\[1\]: start must be before end"):
        merge_intervals([iv(1, 2), (t(3), t(3))])


@pytest.mark.parametrize("bad", [None, 5, "intervals", {"start": t(1), "end": t(2)}])
def test_merge_rejects_non_iterable_collections(bad):
    with pytest.raises(IntervalError, match="iterable of interval records"):
        merge_intervals(bad)


def test_find_gaps_and_total_duration_helpers():
    records = [iv(1, 2), iv(4, 5), iv(3, 4)]
    assert find_gaps(records) == (iv(2, 3),)
    assert find_gaps([]) == ()
    assert total_duration(records) == timedelta(hours=3)
    assert total_duration([]) == timedelta()


# Intersection


def test_intersect_basic_overlap():
    assert intersect_intervals([iv(1, 5)], [iv(3, 8)]) == (iv(3, 5),)


def test_intersect_multiple_runs():
    left = [iv(1, 4), iv(6, 10)]
    right = [iv(2, 3), iv(3, 7), iv(9, 12)]
    assert intersect_intervals(left, right) == (iv(2, 4), iv(6, 7), iv(9, 10))


def test_intersect_touching_intervals_is_empty():
    assert intersect_intervals([iv(1, 2)], [iv(2, 3)]) == ()


def test_intersect_with_empty_side():
    assert intersect_intervals([], [iv(1, 2)]) == ()
    assert intersect_intervals([iv(1, 2)], []) == ()


def test_intersect_is_symmetric():
    left = [iv(1, 3), iv(5, 9)]
    right = [iv(2, 6), iv(8, 11)]
    assert intersect_intervals(left, right) == intersect_intervals(right, left)


def test_intersect_validates_both_sides():
    with pytest.raises(IntervalError):
        intersect_intervals([iv(1, 2)], [("bad", t(3))])


# Subtraction


def test_subtract_hole_in_middle():
    assert subtract_intervals([iv(1, 5)], [iv(2, 3)]) == (iv(1, 2), iv(3, 5))


def test_subtract_trims_edges():
    assert subtract_intervals([iv(1, 5)], [iv(0, 2), iv(4, 6)]) == (iv(2, 4),)


def test_subtract_full_cover_returns_empty():
    assert subtract_intervals([iv(2, 4)], [iv(1, 5)]) == ()
    assert subtract_intervals([iv(2, 4)], [iv(2, 4)]) == ()


def test_subtract_touching_cut_leaves_base_intact():
    assert subtract_intervals([iv(2, 4)], [iv(1, 2), iv(4, 5)]) == (iv(2, 4),)


def test_subtract_empty_inputs():
    assert subtract_intervals([], [iv(1, 2)]) == ()
    assert subtract_intervals([iv(2, 3)], []) == (iv(2, 3),)


def test_subtract_cut_spanning_multiple_base_runs():
    base = [iv(1, 3), iv(4, 6), iv(7, 9)]
    assert subtract_intervals(base, [iv(2, 8)]) == (iv(1, 2), iv(8, 9))


def test_subtract_merges_base_before_cutting():
    base = [iv(3, 6), iv(1, 4)]
    assert subtract_intervals(base, [iv(4, 5)]) == (iv(1, 4), iv(5, 6))


def test_subtract_and_intersect_partition_base():
    base = [iv(1, 6), iv(8, 12)]
    other = [iv(0, 2), iv(5, 9), iv(11, 13)]
    kept = subtract_intervals(base, other)
    shared = intersect_intervals(base, other)
    assert total_duration(kept) + total_duration(shared) == total_duration(base)
    assert intersect_intervals(kept, shared) == ()
    assert merge_intervals([*kept, *shared]).merged == merge_intervals(base).merged
