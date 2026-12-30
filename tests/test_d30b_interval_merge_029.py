"""Unit tests for repo_ready.d30b_interval_merge_029."""

from __future__ import annotations

import dataclasses
import itertools
from datetime import date, datetime, timedelta, timezone

import pytest

from repo_ready.d30b_interval_merge_029 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def t(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(t(a), t(b))


def spans(intervals: list[Interval]) -> list[tuple[float, float]]:
    """Express intervals as hour offsets for compact assertions."""
    return [
        ((i.start - BASE) / timedelta(hours=1), (i.end - BASE) / timedelta(hours=1))
        for i in intervals
    ]


# --- Interval -------------------------------------------------------------


def test_interval_keeps_utc_values() -> None:
    value = Interval(t(1), t(2))
    assert value.start == t(1)
    assert value.end == t(2)
    assert value.start.utcoffset() == timedelta(0)


def test_interval_normalises_offsets_to_utc() -> None:
    tz = timezone(timedelta(hours=2))
    value = Interval(datetime(2026, 1, 1, 3, tzinfo=tz), datetime(2026, 1, 1, 4, tzinfo=tz))
    assert value.start == t(1)
    assert value.end == t(2)
    assert value.start.tzinfo == UTC


def test_interval_duration() -> None:
    assert iv(1, 3.5).duration == timedelta(hours=2.5)


def test_interval_is_frozen() -> None:
    value = iv(0, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        value.start = t(5)  # type: ignore[misc]


@pytest.mark.parametrize("start,end", [(1, 1), (2, 1)])
def test_interval_rejects_empty_or_reversed(start: float, end: float) -> None:
    with pytest.raises(ValueError, match="end must be after start"):
        iv(start, end)


def test_interval_rejects_naive_datetimes() -> None:
    naive = datetime(2026, 1, 1, 1)
    with pytest.raises(ValueError, match="timezone-aware"):
        Interval(naive, t(2))
    with pytest.raises(ValueError, match="timezone-aware"):
        Interval(t(1), naive)


@pytest.mark.parametrize("bad", ["2026-01-01", None, 1, date(2026, 1, 1)])
def test_interval_rejects_non_datetime(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a datetime"):
        Interval(bad, t(2))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a datetime"):
        Interval(t(1), bad)  # type: ignore[arg-type]


def test_error_messages_do_not_echo_values() -> None:
    with pytest.raises(TypeError) as info:
        Interval("secret-value", t(2))  # type: ignore[arg-type]
    assert "secret-value" not in str(info.value)


# --- merge_intervals ------------------------------------------------------


def test_merge_empty_input() -> None:
    assert merge_intervals([]) == []
    assert merge_intervals(()) == []


def test_merge_single_interval() -> None:
    assert merge_intervals([iv(1, 2)]) == [iv(1, 2)]


def test_merge_keeps_disjoint_intervals_sorted() -> None:
    assert spans(merge_intervals([iv(5, 6), iv(1, 2)])) == [(1, 2), (5, 6)]


def test_merge_overlapping_intervals() -> None:
    assert spans(merge_intervals([iv(1, 4), iv(3, 6)])) == [(1, 6)]


def test_merge_touching_half_open_intervals() -> None:
    assert spans(merge_intervals([iv(1, 2), iv(2, 3)])) == [(1, 3)]


def test_merge_contained_interval() -> None:
    assert spans(merge_intervals([iv(0, 10), iv(2, 3)])) == [(0, 10)]


def test_merge_duplicates() -> None:
    assert spans(merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)])) == [(1, 2)]


def test_merge_accepts_tuples_and_generators() -> None:
    gen = ((t(a), t(b)) for a, b in [(3, 4), (1, 2)])
    assert spans(merge_intervals(gen)) == [(1, 2), (3, 4)]


def test_merge_is_order_independent() -> None:
    items = [iv(1, 3), iv(2, 5), iv(7, 8), iv(8, 9)]
    expected = merge_intervals(items)
    for perm in itertools.permutations(items):
        assert merge_intervals(perm) == expected
    assert spans(expected) == [(1, 5), (7, 9)]


def test_merge_mixes_timezones() -> None:
    tz = timezone(timedelta(hours=-5))
    local = Interval(datetime(2025, 12, 31, 22, tzinfo=tz), datetime(2025, 12, 31, 23, tzinfo=tz))
    assert merge_intervals([local, iv(1, 2)]) == [iv(1, 2), iv(3, 4)]
    adjacent = Interval(datetime(2025, 12, 31, 20, tzinfo=tz), datetime(2025, 12, 31, 21, tzinfo=tz))
    assert spans(merge_intervals([adjacent, iv(0, 1)])) == [(0, 2)]


def test_merge_does_not_mutate_input() -> None:
    items = [iv(3, 4), iv(1, 2)]
    snapshot = list(items)
    merge_intervals(items)
    assert items == snapshot


@pytest.mark.parametrize("bad", [None, 5, "abc", b"ab"])
def test_merge_rejects_non_iterable_or_text(bad: object) -> None:
    with pytest.raises(TypeError, match="iterable of intervals"):
        merge_intervals(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_item",
    [None, 3, "ab", (t(1),), (t(1), t(2), t(3)), [t(1), t(2)], (t(2), t(1))],
)
def test_merge_rejects_malformed_items(bad_item: object) -> None:
    if isinstance(bad_item, tuple) and len(bad_item) == 2:
        with pytest.raises(ValueError):
            merge_intervals([bad_item])  # type: ignore[list-item]
        return
    with pytest.raises(TypeError, match="Interval or a"):
        merge_intervals([bad_item])  # type: ignore[list-item]


def test_merge_rejects_tuple_with_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        merge_intervals([(datetime(2026, 1, 1), t(2))])  # type: ignore[list-item]


# --- intersect_intervals --------------------------------------------------


def test_intersect_empty_inputs() -> None:
    assert intersect_intervals([], []) == []
    assert intersect_intervals([], [iv(1, 2)]) == []
    assert intersect_intervals([iv(1, 2)], []) == []


def test_intersect_disjoint() -> None:
    assert intersect_intervals([iv(1, 2)], [iv(3, 4)]) == []


def test_intersect_touching_is_empty() -> None:
    assert intersect_intervals([iv(1, 2)], [iv(2, 3)]) == []


def test_intersect_overlap() -> None:
    assert spans(intersect_intervals([iv(1, 4)], [iv(3, 6)])) == [(3, 4)]


def test_intersect_contained() -> None:
    assert spans(intersect_intervals([iv(0, 10)], [iv(2, 3)])) == [(2, 3)]


def test_intersect_multiple_pieces() -> None:
    first = [iv(0, 3), iv(5, 9)]
    second = [iv(2, 6), iv(8, 10)]
    assert spans(intersect_intervals(first, second)) == [(2, 3), (5, 6), (8, 9)]


def test_intersect_is_symmetric_and_handles_unsorted_input() -> None:
    a = [iv(5, 9), iv(0, 3)]
    b = [iv(8, 10), iv(2, 6)]
    assert intersect_intervals(a, b) == intersect_intervals(b, a)
    assert spans(intersect_intervals(a, b)) == [(2, 3), (5, 6), (8, 9)]


def test_intersect_rejects_malformed_input() -> None:
    with pytest.raises(TypeError):
        intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        intersect_intervals([iv(1, 2)], [42])  # type: ignore[list-item]


# --- subtract_intervals ---------------------------------------------------


def test_subtract_empty_cases() -> None:
    assert subtract_intervals([], [iv(1, 2)]) == []
    assert subtract_intervals([iv(1, 2)], []) == [iv(1, 2)]


def test_subtract_disjoint_keeps_minuend() -> None:
    assert subtract_intervals([iv(1, 2)], [iv(3, 4)]) == [iv(1, 2)]


def test_subtract_touching_keeps_minuend() -> None:
    assert subtract_intervals([iv(1, 2)], [iv(2, 3)]) == [iv(1, 2)]
    assert subtract_intervals([iv(2, 3)], [iv(1, 2)]) == [iv(2, 3)]


def test_subtract_full_cover_removes_everything() -> None:
    assert subtract_intervals([iv(2, 3)], [iv(0, 10)]) == []


def test_subtract_middle_splits_in_two() -> None:
    assert spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])) == [(0, 3), (5, 10)]


def test_subtract_trims_edges() -> None:
    assert spans(subtract_intervals([iv(0, 10)], [iv(-5, 2)])) == [(2, 10)]
    assert spans(subtract_intervals([iv(0, 10)], [iv(8, 20)])) == [(0, 8)]


def test_subtract_many_cuts() -> None:
    cuts = [iv(1, 2), iv(2.5, 3), iv(4, 4.5), iv(4.2, 6)]
    assert spans(subtract_intervals([iv(0, 10)], cuts)) == [(0, 1), (2, 2.5), (3, 4), (6, 10)]


def test_subtract_rejects_malformed_input() -> None:
    with pytest.raises(TypeError):
        subtract_intervals([iv(1, 2)], "nope")
    with pytest.raises(ValueError):
        subtract_intervals([iv(1, 2)], [(t(3), t(3))])


# --- find_gaps ------------------------------------------------------------


def test_gaps_empty_input_without_window() -> None:
    assert find_gaps([]) == []


def test_gaps_single_interval_has_no_gaps() -> None:
    assert find_gaps([iv(1, 2)]) == []


def test_gaps_between_intervals() -> None:
    assert spans(find_gaps([iv(5, 6), iv(1, 2), iv(3, 4)])) == [(2, 3), (4, 5)]


def test_gaps_none_between_touching_or_overlapping() -> None:
    assert find_gaps([iv(1, 2), iv(2, 3), iv(2.5, 4)]) == []


def test_gaps_with_window_and_empty_input() -> None:
    assert find_gaps([], window=iv(1, 4)) == [iv(1, 4)]


def test_gaps_with_window_outside_intervals() -> None:
    assert spans(find_gaps([iv(2, 3)], window=iv(0, 5))) == [(0, 2), (3, 5)]


def test_gaps_with_window_fully_covered() -> None:
    assert find_gaps([iv(0, 10)], window=iv(2, 5)) == []


def test_gaps_with_window_clips_intervals() -> None:
    assert spans(find_gaps([iv(-3, 1), iv(4, 20)], window=(t(0), t(5)))) == [(1, 4)]


def test_gaps_with_window_accepts_tuple() -> None:
    assert find_gaps([], window=(t(0), t(1))) == [iv(0, 1)]


def test_gaps_rejects_malformed_window() -> None:
    with pytest.raises(TypeError, match="Interval or a"):
        find_gaps([iv(1, 2)], window=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        find_gaps([iv(1, 2)], window=(t(3), t(3)))


def test_gaps_rejects_non_iterable() -> None:
    with pytest.raises(TypeError):
        find_gaps(None)  # type: ignore[arg-type]


# --- total_duration -------------------------------------------------------


def test_total_duration_empty_is_zero() -> None:
    assert total_duration([]) == timedelta(0)


def test_total_duration_sums_disjoint() -> None:
    assert total_duration([iv(0, 1), iv(2, 4)]) == timedelta(hours=3)


def test_total_duration_counts_overlap_once() -> None:
    assert total_duration([iv(0, 2), iv(1, 3), iv(3, 4)]) == timedelta(hours=4)


def test_total_duration_rejects_malformed_input() -> None:
    with pytest.raises(TypeError):
        total_duration(["bad"])  # type: ignore[list-item]
