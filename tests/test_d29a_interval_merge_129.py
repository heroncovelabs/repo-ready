import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_129 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def at(hours: float) -> datetime:
    return BASE + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


class TestIntervalConstruction(unittest.TestCase):
    def test_basic_fields_and_duration(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.start, at(1))
        self.assertEqual(item.end, at(3))
        self.assertEqual(item.duration, timedelta(hours=2))

    def test_non_utc_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 12, tzinfo=plus_two), datetime(2024, 1, 1, 13, tzinfo=plus_two))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.start, datetime(2024, 1, 1, 10, tzinfo=UTC))
        self.assertEqual(item.end, datetime(2024, 1, 1, 11, tzinfo=UTC))

    def test_equal_instants_in_different_zones_compare_equal(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2024, 1, 1, 1, tzinfo=plus_one), at(2))
        self.assertEqual(a, iv(0, 2))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2024-01-01T00:00:00Z", at(1))

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 1700000000)

    def test_rejects_date_instead_of_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval(date(2024, 1, 1), at(1))

    def test_rejects_none_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))
        with self.assertRaises(TypeError):
            Interval(at(0), None)

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_bound_outside_utc_range(self) -> None:
        # datetime.min with a positive offset cannot be converted to UTC.
        plus_five = timezone(timedelta(hours=5))
        low = datetime.min.replace(tzinfo=plus_five)
        with self.assertRaises(ValueError):
            Interval(low, at(1))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), [iv(1, 2), iv(5, 6)])

    def test_overlapping_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 4), iv(3, 6)]), [iv(1, 6)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3)]), [iv(1, 10)])

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_one_second_gap_stays_separate(self) -> None:
        later = Interval(at(2) + timedelta(seconds=1), at(3))
        self.assertEqual(merge_intervals([iv(1, 2), later]), [iv(1, 2), later])

    def test_order_independent(self) -> None:
        items = [iv(5, 7), iv(0, 2), iv(1, 3), iv(6, 9)]
        expected = [iv(0, 3), iv(5, 9)]
        self.assertEqual(merge_intervals(items), expected)
        self.assertEqual(merge_intervals(list(reversed(items))), expected)

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(i, i + 1) for i in (0, 1)), [iv(0, 2)])

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")

    def test_rejects_bytes_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")

    def test_rejects_none_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)

    def test_rejects_non_iterable_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(42)

    def test_rejects_non_interval_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(1), at(2))])

    def test_rejects_list_record_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([None])


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(3, 8)]), [iv(3, 5)])

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 4)]), [iv(2, 4)])

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), [])

    def test_multiple_pieces(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(first, second), [iv(2, 3), iv(5, 6), iv(8, 9)])

    def test_unsorted_and_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(intersect_intervals([iv(4, 6), iv(0, 2), iv(1, 5)], [iv(0, 10)]), [iv(0, 6)])

    def test_symmetric(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(first, second), intersect_intervals(second, first))

    def test_rejects_invalid_operands(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], "xy")
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(1, 3)], []), [iv(0, 3)])

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), [])

    def test_subtrahend_covers_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), [])

    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), [iv(0, 3), iv(5, 10)])

    def test_trim_left_and_right(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(-5, 2), iv(8, 20)]), [iv(2, 8)])

    def test_touching_subtrahend_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), [iv(0, 2)])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), [iv(2, 4)])

    def test_multiple_holes(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 12)], [iv(1, 2), iv(4, 5), iv(9, 10)]),
            [iv(0, 1), iv(2, 4), iv(5, 9), iv(10, 12)],
        )

    def test_multiple_minuend_intervals_share_subtrahend(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 4), iv(6, 10)], [iv(3, 7)]),
            [iv(0, 3), iv(7, 10)],
        )

    def test_result_is_canonical_and_sorted(self) -> None:
        result = subtract_intervals([iv(5, 9), iv(0, 3)], [iv(1, 2), iv(7, 8)])
        self.assertEqual(result, [iv(0, 1), iv(2, 3), iv(5, 7), iv(8, 9)])

    def test_rejects_invalid_operands(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals(iv(0, 1), [])
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 24)), [iv(0, 24)])

    def test_gaps_reported_exactly(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 4), iv(6, 7)], iv(0, 10)),
            [iv(0, 2), iv(4, 6), iv(7, 10)],
        )

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(-10, -5), iv(20, 30)], iv(0, 10)), [iv(0, 10)])

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(-1, 11)], iv(0, 10)), [])

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5), iv(5, 10)], iv(0, 10)), [])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))
        with self.assertRaises(TypeError):
            find_gaps([], None)

    def test_rejects_invalid_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(["x"], iv(0, 1))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), timedelta(hours=3))

    def test_duration_matches_coverage_identity(self) -> None:
        items = [iv(0, 5), iv(3, 9), iv(12, 13)]
        covered = total_duration(items)
        gaps = total_duration(find_gaps(items, iv(0, 24)))
        self.assertEqual(covered + gaps, timedelta(hours=24))

    def test_rejects_invalid_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(0, 1), 5])


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_identical(self) -> None:
        items = [iv(4, 8), iv(0, 2), iv(1, 3)]
        self.assertEqual(merge_intervals(items), merge_intervals(items))
        self.assertEqual(
            subtract_intervals(items, [iv(2, 5)]), subtract_intervals(items, [iv(2, 5)])
        )


if __name__ == "__main__":
    unittest.main()
