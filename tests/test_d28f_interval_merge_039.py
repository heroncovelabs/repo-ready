import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_039 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS2 = timezone(timedelta(hours=2))


def at(hour: int, minute: int = 0, day: int = 1) -> datetime:
    return datetime(2026, 1, day, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    """Interval between whole hours on 2026-01-01 UTC."""
    return Interval(at(a), at(b))


def spans(intervals) -> list[tuple[int, int]]:
    """Render intervals as whole-hour (start, end) pairs for compact assertions."""
    return [(i.start.hour + i.start.minute / 60, i.end.hour + i.end.minute / 60) for i in intervals]


class TestInterval(unittest.TestCase):
    def test_normalises_offsets_to_utc(self) -> None:
        local = Interval(datetime(2026, 1, 1, 12, tzinfo=PLUS2), datetime(2026, 1, 1, 14, tzinfo=PLUS2))
        self.assertEqual(local, iv(10, 12))
        self.assertEqual(local.start.utcoffset(), timedelta(0))

    def test_duration_and_is_empty(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))
        self.assertTrue(iv(4, 4).is_empty)
        self.assertEqual(iv(4, 4).duration, timedelta(0))
        self.assertFalse(iv(4, 5).is_empty)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = at(0)  # type: ignore[misc]

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]

    def test_rejects_date_instead_of_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), at(1))  # type: ignore[arg-type]

    def test_rejects_none_bound(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 0), at(1))

    def test_rejects_reversed_bounds(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(3), at(2))

    def test_rejects_utc_conversion_overflow(self) -> None:
        far = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(far, at(1))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval_kept(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_merged(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 4), iv(2, 6)])), [(1, 6)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(3, 4)])), [(1, 10)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_one_second_gap_stays_separate(self) -> None:
        gap_start = at(2)
        a = Interval(at(1), gap_start)
        b = Interval(gap_start + timedelta(seconds=1), at(3))
        self.assertEqual(merge_intervals([a, b]), (a, b))

    def test_empty_intervals_dropped(self) -> None:
        self.assertEqual(merge_intervals([iv(2, 2), iv(5, 5)]), ())
        self.assertEqual(merge_intervals([iv(2, 2), iv(1, 3)]), (iv(1, 3),))

    def test_output_sorted_regardless_of_input_order(self) -> None:
        result = merge_intervals([iv(7, 8), iv(1, 2), iv(4, 5)])
        self.assertEqual(spans(result), [(1, 2), (4, 5), (7, 8)])

    def test_order_independent_and_idempotent(self) -> None:
        items = [iv(5, 9), iv(1, 2), iv(2, 3), iv(8, 10)]
        once = merge_intervals(items)
        self.assertEqual(merge_intervals(reversed(items)), once)
        self.assertEqual(merge_intervals(once), once)

    def test_accepts_generator(self) -> None:
        self.assertEqual(spans(merge_intervals(iv(i, i + 1) for i in range(3))), [(0, 3)])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_non_interval_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), (at(3), at(4))])  # type: ignore[list-item]

    def test_rejects_list_item_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(1), at(2)]])  # type: ignore[list-item]

    def test_rejects_none_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())

    def test_one_side_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 5)], []), ())
        self.assertEqual(intersect_intervals([], [iv(1, 5)]), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 4)], [iv(3, 6)])), [(3, 4)])

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_contained(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 10)], [iv(2, 3)])), [(2, 3)])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 5), iv(7, 9)]
        b = [iv(3, 8)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(3, 5), (7, 8)])

    def test_inputs_may_overlap_internally(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 3), iv(2, 6)], [iv(1, 4)])), [(1, 4)])

    def test_symmetric(self) -> None:
        a = [iv(0, 5), iv(7, 9)]
        b = [iv(3, 8)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_first_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]

    def test_rejects_bad_second_argument_item(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [{"start": 1}])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_removals(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], []), (iv(1, 3),))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 3)]), ())

    def test_removal_covers_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(0, 10)]), ())

    def test_removal_in_middle_splits(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)])

    def test_touching_removal_leaves_base_intact(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [iv(3, 4)])), [(1, 3)])
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [iv(0, 1)])), [(1, 3)])

    def test_multiple_removals_on_one_base(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(2, 3), iv(3, 4), iv(8, 12)])
        self.assertEqual(spans(result), [(0, 2), (4, 8)])

    def test_overlapping_removals(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(2, 5), iv(4, 6)])
        self.assertEqual(spans(result), [(0, 2), (6, 10)])

    def test_multiple_base_pieces(self) -> None:
        result = subtract_intervals([iv(0, 2), iv(4, 8)], [iv(1, 5)])
        self.assertEqual(spans(result), [(0, 1), (5, 8)])

    def test_removal_entirely_outside(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2)], [iv(5, 6)])), [(1, 2)])

    def test_empty_removal_interval_ignored(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 4)], [iv(2, 2)])), [(1, 4)])

    def test_rejects_non_iterable_remove(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], 5)  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_gaps_inside_window(self) -> None:
        self.assertEqual(spans(find_gaps([iv(1, 2), iv(3, 4)], iv(0, 6))), [(0, 1), (2, 3), (4, 6)])

    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 6)), (iv(0, 6),))

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(3, 6)], iv(1, 5)), ())

    def test_empty_window(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)], iv(4, 4)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)], iv(5, 6)), (iv(5, 6),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]

    def test_rejects_malformed_interval_in_list(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(0, 1))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sum_of_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3)]), timedelta(hours=3))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 4)]), timedelta(hours=4))

    def test_empty_intervals_contribute_nothing(self) -> None:
        self.assertEqual(total_duration([iv(2, 2)]), timedelta(0))

    def test_sub_second_precision_kept(self) -> None:
        a = Interval(at(0), at(0) + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_item(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(0, 1), 3600])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(iv(0, 1))  # type: ignore[arg-type]


class TestPartitionIdentity(unittest.TestCase):
    """Gaps and intersections must partition the window exactly."""

    def test_window_equals_intersection_plus_gaps(self) -> None:
        items = [iv(1, 3), iv(5, 7), iv(6, 9)]
        window = iv(0, 10)
        inside = total_duration(intersect_intervals(items, [window]))
        gaps = total_duration(find_gaps(items, window))
        self.assertEqual(inside + gaps, window.duration)


if __name__ == "__main__":
    unittest.main()
