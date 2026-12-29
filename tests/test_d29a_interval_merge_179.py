import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_179 import (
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


def pairs(items) -> list[tuple[int, int]]:
    """Express intervals as whole-hour offsets from BASE for compact assertions."""
    return [
        (int((i.start - BASE) / timedelta(hours=1)), int((i.end - BASE) / timedelta(hours=1)))
        for i in items
    ]


class TestIntervalConstruction(unittest.TestCase):
    def test_valid_interval_exposes_duration(self) -> None:
        item = iv(1, 4)
        self.assertEqual(item.duration, timedelta(hours=3))

    def test_is_frozen(self) -> None:
        item = iv(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.start = at(0)  # type: ignore[misc]

    def test_non_utc_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), at(2))
        self.assertEqual(item.start, at(1))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_equal_instants_in_different_zones_compare_equal(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), at(4))
        self.assertEqual(a, iv(1, 4))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 1767225600)  # type: ignore[arg-type]

    def test_rejects_none_bound(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2026, 1, 1, 1))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(2))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(3), at(2))

    def test_overlaps_is_half_open(self) -> None:
        self.assertFalse(iv(0, 2).overlaps(iv(2, 4)))
        self.assertTrue(iv(0, 3).overlaps(iv(2, 4)))

    def test_overlaps_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            iv(0, 2).overlaps((at(1), at(3)))  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval_is_unchanged(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2)])), [(1, 2)])

    def test_overlapping_intervals_are_coalesced(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 3), iv(2, 5)])), [(0, 5)])

    def test_adjacent_intervals_are_coalesced(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 2), iv(2, 4)])), [(0, 4)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(0, 10), iv(2, 3)])), [(0, 10)])

    def test_disjoint_intervals_stay_separate(self) -> None:
        self.assertEqual(
            pairs(merge_intervals([iv(5, 6), iv(0, 1)])), [(0, 1), (5, 6)]
        )

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        items = [iv(8, 9), iv(0, 1), iv(4, 5), iv(0, 2)]
        self.assertEqual(
            pairs(merge_intervals(items)), [(0, 2), (4, 5), (8, 9)]
        )
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_duplicates_are_collapsed(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(pairs(merge_intervals(iter([iv(0, 1), iv(1, 2)]))), [(0, 2)])

    def test_rejects_none_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_single_interval_not_wrapped_in_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_string_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_bytes_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")  # type: ignore[arg-type]

    def test_rejects_tuple_record_instead_of_interval(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(at(0), at(1))])  # type: ignore[list-item]

    def test_rejects_list_record_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), None])  # type: ignore[list-item]

    def test_rejects_integer_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([1, 2])  # type: ignore[list-item]

    def test_zero_is_not_treated_as_empty_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(0)  # type: ignore[arg-type]

    def test_does_not_mutate_input_list(self) -> None:
        items = [iv(3, 4), iv(0, 1)]
        merge_intervals(items)
        self.assertEqual(items, [iv(3, 4), iv(0, 1)])


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_simple_overlap(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(0, 4)], [iv(2, 6)])), [(2, 4)])

    def test_touching_intervals_have_no_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 10)]
        self.assertEqual(pairs(intersect_intervals(a, b)), [(2, 3), (5, 6), (8, 9)])

    def test_containment(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(0, 10)], [iv(3, 4)])), [(3, 4)])

    def test_is_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            pairs(intersect_intervals([iv(0, 2), iv(1, 5)], [iv(3, 4)])), [(3, 4)]
        )

    def test_rejects_invalid_second_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [(at(0), at(1))])  # type: ignore[list-item]

    def test_rejects_none_first_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_subtract_nothing_returns_merged_first(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 2), iv(1, 3)], [])), [(0, 3)])

    def test_subtract_from_empty_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 5)]), ())

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_middle_cut_splits_interval(self) -> None:
        self.assertEqual(
            pairs(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)]
        )

    def test_left_and_right_trim(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 4)], [iv(0, 1)])), [(1, 4)])
        self.assertEqual(pairs(subtract_intervals([iv(0, 4)], [iv(3, 9)])), [(0, 3)])

    def test_touching_subtrahend_removes_nothing(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(0, 2)], [iv(2, 4)])), [(0, 2)])

    def test_multiple_cuts(self) -> None:
        a = [iv(0, 10)]
        b = [iv(1, 2), iv(4, 5), iv(8, 12)]
        self.assertEqual(
            pairs(subtract_intervals(a, b)), [(0, 1), (2, 4), (5, 8)]
        )

    def test_is_not_symmetric(self) -> None:
        a = [iv(0, 4)]
        b = [iv(2, 6)]
        self.assertEqual(pairs(subtract_intervals(a, b)), [(0, 2)])
        self.assertEqual(pairs(subtract_intervals(b, a)), [(4, 6)])

    def test_result_plus_intersection_equals_original(self) -> None:
        a = [iv(0, 7), iv(9, 12)]
        b = [iv(3, 10)]
        remainder = subtract_intervals(a, b)
        overlap = intersect_intervals(a, b)
        self.assertEqual(total_duration(remainder + overlap), total_duration(a))
        self.assertEqual(intersect_intervals(remainder, overlap), ())

    def test_rejects_invalid_record_in_subtrahend(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], ["not-an-interval"])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_single_interval_has_no_interior_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)]), ())

    def test_interior_gaps_reported_exactly(self) -> None:
        self.assertEqual(
            pairs(find_gaps([iv(0, 2), iv(5, 6), iv(9, 10)])), [(2, 5), (6, 9)]
        )

    def test_adjacent_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)]), ())

    def test_overlapping_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(2, 4)]), ())

    def test_gap_durations_are_exact(self) -> None:
        gaps = find_gaps([iv(0, 1), Interval(at(1, 30), at(2))])
        self.assertEqual(gaps[0].duration, timedelta(minutes=30))

    def test_window_reports_leading_and_trailing_gaps(self) -> None:
        gaps = find_gaps([iv(2, 4)], window=iv(0, 10))
        self.assertEqual(pairs(gaps), [(0, 2), (4, 10)])

    def test_window_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 5)), ())

    def test_window_with_no_intervals_is_one_gap(self) -> None:
        self.assertEqual(pairs(find_gaps([], window=iv(1, 3))), [(1, 3)])

    def test_intervals_outside_window_are_ignored(self) -> None:
        self.assertEqual(pairs(find_gaps([iv(20, 30)], window=iv(0, 5))), [(0, 5)])

    def test_rejects_wrong_window_type(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window=(at(0), at(2)))  # type: ignore[arg-type]

    def test_rejects_invalid_record(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1), "x"])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 8)]), timedelta(hours=4))

    def test_overlaps_are_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_adjacent_intervals_sum_exactly(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), timedelta(hours=3))

    def test_order_does_not_matter(self) -> None:
        self.assertEqual(
            total_duration([iv(5, 6), iv(0, 2)]), total_duration([iv(0, 2), iv(5, 6)])
        )

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]

    def test_rejects_invalid_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([{"start": at(0), "end": at(1)}])  # type: ignore[list-item]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_return_identical_results(self) -> None:
        items = [iv(4, 9), iv(0, 2), iv(1, 3), iv(12, 14)]
        first = merge_intervals(items)
        for _ in range(3):
            self.assertEqual(merge_intervals(items), first)
            self.assertEqual(
                find_gaps(items, window=iv(0, 20)), find_gaps(items, window=iv(0, 20))
            )


if __name__ == "__main__":
    unittest.main()
