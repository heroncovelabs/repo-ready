import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_079 import (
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


def pairs(items: list[Interval]) -> list[tuple[datetime, datetime]]:
    return [(i.start, i.end) for i in items]


class TestInterval(unittest.TestCase):
    def test_normalises_offset_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 5, tzinfo=plus_two), at(4))
        self.assertEqual(item.start, at(3))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(0, 1).start = at(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), 3600)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_utc_conversion_overflow(self) -> None:
        far = timezone(timedelta(hours=5))
        low = datetime.min.replace(tzinfo=far)
        with self.assertRaises(ValueError):
            Interval(low, at(1))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])
        self.assertEqual(merge_intervals(iter([])), [])

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_merge(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 3), iv(2, 5)])), [(at(0), at(5))])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 2), iv(2, 4)])), [(at(0), at(4))])

    def test_disjoint_kept_sorted(self) -> None:
        result = merge_intervals([iv(5, 6), iv(0, 1), iv(3, 4)])
        self.assertEqual(result, [iv(0, 1), iv(3, 4), iv(5, 6)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), [iv(0, 10)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_order_independent(self) -> None:
        a = [iv(0, 2), iv(1, 4), iv(6, 7), iv(9, 10)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))

    def test_mixed_offsets_compare_as_utc(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2026, 1, 1, 1, tzinfo=plus_one), at(2))  # 00:00Z-02:00Z
        self.assertEqual(merge_intervals([a, iv(1, 3)]), [iv(0, 3)])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(1), at(2))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 4)], [iv(2, 6)]), [iv(2, 4)])

    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_touching_boundary_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), [])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 10)]
        self.assertEqual(intersect_intervals(a, b), [iv(2, 3), iv(5, 6), iv(8, 9)])

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(3, 4)]), [iv(3, 4)])

    def test_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], ["x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), [iv(0, 3), iv(5, 10)])

    def test_full_cover_removes_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), [])

    def test_no_overlap_unchanged(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), [iv(0, 2)])

    def test_touching_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), [iv(0, 2)])

    def test_trim_start_and_end(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(-1, 1)]), [iv(1, 5)])
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(4, 9)]), [iv(0, 4)])

    def test_multiple_cuts(self) -> None:
        base = [iv(0, 10)]
        cuts = [iv(1, 2), iv(3, 4), iv(8, 12)]
        self.assertEqual(subtract_intervals(base, cuts), [iv(0, 1), iv(2, 3), iv(4, 8)])

    def test_empty_remove_returns_merged_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(1, 3)], []), [iv(0, 3)])

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), [])

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals("ab", [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_gaps_between_and_around(self) -> None:
        gaps = find_gaps([iv(2, 3), iv(5, 6)], at(0), at(8))
        self.assertEqual(gaps, [iv(0, 2), iv(3, 5), iv(6, 8)])

    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], at(0), at(4)), [iv(0, 4)])

    def test_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], at(0), at(4)), [])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(-5, -1), iv(10, 12)], at(0), at(4)), [iv(0, 4)])

    def test_partial_overlap_clipped(self) -> None:
        self.assertEqual(find_gaps([iv(-2, 1), iv(3, 9)], at(0), at(5)), [iv(1, 3)])

    def test_window_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([], at(1), at(1))
        with self.assertRaises(ValueError):
            find_gaps([], at(2), at(1))

    def test_window_must_be_aware_datetimes(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([], datetime(2026, 1, 1), at(1))
        with self.assertRaises(TypeError):
            find_gaps([], "2026-01-01", at(1))  # type: ignore[arg-type]

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([(at(0), at(1))], at(0), at(2))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), timedelta(hours=3))

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1, 2])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
