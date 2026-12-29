import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_199 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def t(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(t(start_hour), t(end_hour))


class TestInterval(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 12, tzinfo=plus_two), t(11))
        self.assertEqual(item.start, t(10))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_duration_and_is_empty(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))
        self.assertFalse(iv(1, 3).is_empty)
        self.assertTrue(iv(2, 2).is_empty)
        self.assertEqual(iv(2, 2).duration, timedelta(0))

    def test_zero_length_and_boundary_instants_are_allowed(self) -> None:
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        item = Interval(epoch, epoch)
        self.assertTrue(item.is_empty)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            iv(1, 2).start = t(0)  # type: ignore[misc]

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), t(2))
        with self.assertRaises(ValueError):
            Interval(t(1), datetime(2026, 1, 1, 2))

    def test_non_datetime_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T01:00:00Z", t(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(t(1), None)  # type: ignore[arg-type]

    def test_end_before_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            iv(3, 1)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_intervals_coalesce(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), [iv(1, 5)])

    def test_touching_intervals_coalesce(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_contained_and_duplicate_intervals(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10)]), [iv(1, 10)])

    def test_disjoint_intervals_sorted(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), [iv(1, 2), iv(5, 6)])

    def test_empty_intervals_dropped(self) -> None:
        self.assertEqual(merge_intervals([iv(2, 2), iv(1, 2)]), [iv(1, 2)])
        self.assertEqual(merge_intervals([iv(2, 2)]), [])

    def test_order_independent(self) -> None:
        items = [iv(7, 8), iv(1, 3), iv(2, 4), iv(9, 9), iv(4, 5)]
        expected = [iv(1, 5), iv(7, 8)]
        self.assertEqual(merge_intervals(items), expected)
        self.assertEqual(merge_intervals(reversed(items)), expected)
        self.assertEqual(merge_intervals(tuple(items)), expected)

    def test_mixed_timezones_compare_by_instant(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        shifted = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_one), datetime(2026, 1, 1, 4, tzinfo=plus_one))
        self.assertEqual(merge_intervals([iv(0, 1), shifted]), [iv(0, 1), iv(2, 3)])
        touching = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_one), datetime(2026, 1, 1, 3, tzinfo=plus_one))
        self.assertEqual(merge_intervals([iv(0, 1), touching]), [iv(0, 2)])

    def test_invalid_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(t(1), t(2))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]

    def test_invalid_container_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))  # type: ignore[arg-type]


class TestIntersectIntervals(unittest.TestCase):
    def test_basic_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(3, 6)]), [iv(3, 4)])

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 10)]
        self.assertEqual(intersect_intervals(left, right), [iv(2, 3), iv(5, 6), iv(8, 9)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), [iv(2, 3)])

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [(t(1), t(2))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), [iv(0, 3), iv(5, 10)])

    def test_removal_covers_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), [])

    def test_removal_outside_is_noop(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(5, 6)]), [iv(2, 4)])

    def test_removal_touching_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), [iv(2, 4)])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(4, 6)]), [iv(2, 4)])

    def test_removal_trims_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 6)], [iv(0, 3)]), [iv(3, 6)])
        self.assertEqual(subtract_intervals([iv(2, 6)], [iv(5, 9)]), [iv(2, 5)])

    def test_multiple_removals_and_bases(self) -> None:
        base = [iv(0, 4), iv(6, 10)]
        removals = [iv(1, 2), iv(3, 7), iv(9, 12)]
        self.assertEqual(subtract_intervals(base, removals), [iv(0, 1), iv(2, 3), iv(7, 9)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(1, 2)], []), [iv(1, 2)])

    def test_empty_removal_interval_is_noop(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], [iv(2, 2)]), [iv(1, 4)])

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], ["x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_no_window(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2), iv(4, 5), iv(7, 8)]), [iv(2, 4), iv(5, 7)])

    def test_overlapping_and_touching_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(1, 3), iv(2, 4), iv(4, 5)]), [])

    def test_single_interval_has_no_inner_gap(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2)]), [])

    def test_window_reports_leading_and_trailing_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(2, 3)], iv(0, 5)), [iv(0, 2), iv(3, 5)])

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), [])

    def test_empty_intervals_with_window(self) -> None:
        self.assertEqual(find_gaps([], iv(1, 3)), [iv(1, 3)])

    def test_empty_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)], iv(5, 5)), [])

    def test_gaps_are_order_independent(self) -> None:
        items = [iv(7, 8), iv(1, 2), iv(4, 5)]
        self.assertEqual(find_gaps(items), find_gaps(list(reversed(items))))

    def test_invalid_window_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], (t(0), t(3)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], "window")  # type: ignore[arg-type]

    def test_invalid_intervals_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6), iv(10, 11)]), timedelta(hours=7))

    def test_empty_intervals_contribute_nothing(self) -> None:
        self.assertEqual(total_duration([iv(3, 3)]), timedelta(0))

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1, 2])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
