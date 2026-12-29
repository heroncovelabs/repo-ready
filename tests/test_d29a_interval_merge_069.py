import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_069 import (
    Interval,
    find_gaps,
    intersect_intervals,
    make_interval,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return T0 + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


def spans(items) -> list:
    return [(i.start, i.end) for i in items]


class TestInterval(unittest.TestCase):
    def test_duration_and_bounds(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.duration, timedelta(hours=2))
        self.assertEqual(item.start, at(1))
        self.assertEqual(item.end, at(3))

    def test_contains_is_half_open(self) -> None:
        item = iv(1, 3)
        self.assertTrue(item.contains(at(1)))
        self.assertTrue(item.contains(at(2, 59)))
        self.assertFalse(item.contains(at(3)))
        self.assertFalse(item.contains(at(0, 59)))

    def test_normalises_offsets_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 2, 0, tzinfo=plus_two), at(1))
        self.assertEqual(item.start, at(0))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_make_interval_matches_constructor(self) -> None:
        self.assertEqual(make_interval(at(0), at(1)), iv(0, 1))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(FrozenInstanceError):
            item.start = at(5)  # type: ignore[misc]

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1, 1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01T00:00:00Z", 0, None, 1.5, datetime.now().date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_bounds_that_overflow_utc_conversion(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        low = datetime.min.replace(tzinfo=plus_five)
        with self.assertRaises(ValueError):
            Interval(low, at(1))

    def test_contains_rejects_naive_moment(self) -> None:
        with self.assertRaises(ValueError):
            iv(0, 1).contains(datetime(2024, 1, 1, 0, 30))

    def test_contains_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            iv(0, 1).contains("2024-01-01T00:30:00Z")  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), (iv(1, 2), iv(5, 6)))

    def test_overlapping_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(2, 4)]), (iv(0, 4),))

    def test_one_point_gap_stays_separate(self) -> None:
        result = merge_intervals([iv(0, 2), iv(3, 4)])
        self.assertEqual(result, (iv(0, 2), iv(3, 4)))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_order_independent(self) -> None:
        items = [iv(4, 6), iv(0, 1), iv(1, 2), iv(5, 9)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(list(reversed(items))), expected)
        self.assertEqual(expected, (iv(0, 2), iv(4, 9)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_non_interval_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(1), at(2))])  # type: ignore[list-item]

    def test_rejects_list_element_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]

    def test_rejects_none_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 4)], [iv(2, 6)]), (iv(2, 4),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 10)]
        self.assertEqual(
            intersect_intervals(left, right), (iv(2, 3), iv(5, 6), iv(8, 9))
        )

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(3, 4)]), (iv(3, 4),))

    def test_symmetric(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6)]
        self.assertEqual(
            intersect_intervals(left, right), intersect_intervals(right, left)
        )

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [None])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(iv(0, 1), [])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(1, 3)], []), (iv(0, 3),))

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_full_cover_leaves_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10)))

    def test_prefix_and_suffix_cut(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 2)]), (iv(2, 10),))
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(8, 10)]), (iv(0, 8),))

    def test_touching_cut_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_multiple_cuts(self) -> None:
        result = subtract_intervals([iv(0, 12)], [iv(1, 2), iv(4, 5), iv(7, 8), iv(11, 13)])
        self.assertEqual(result, (iv(0, 1), iv(2, 4), iv(5, 7), iv(8, 11)))

    def test_cut_spanning_several_minuend_pieces(self) -> None:
        result = subtract_intervals([iv(0, 2), iv(4, 6), iv(8, 10)], [iv(1, 9)])
        self.assertEqual(result, (iv(0, 1), iv(9, 10)))

    def test_cut_outside_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), (iv(0, 2),))

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], ["not an interval"])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], 5)  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_reports_exact_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(3, 4)], iv(0, 5)),
            (iv(0, 1), iv(2, 3), iv(4, 5)),
        )

    def test_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(3, 6)], iv(1, 5)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(0, 1))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 7)]), timedelta(hours=3))

    def test_sub_second_precision(self) -> None:
        item = Interval(at(0), at(0, 0) + timedelta(microseconds=1))
        self.assertEqual(total_duration([item]), timedelta(microseconds=1))

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([(at(0), at(1))])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
