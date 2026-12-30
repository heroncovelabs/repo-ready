import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_099 import (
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
    """Express intervals as (start_hour, end_hour) for compact assertions."""
    return [
        (int((i.start - BASE).total_seconds() // 3600),
         int((i.end - BASE).total_seconds() // 3600))
        for i in intervals
    ]


class TestInterval(unittest.TestCase):
    def test_happy_path_and_duration(self) -> None:
        i = iv(1, 3)
        self.assertEqual(i.start, at(1))
        self.assertEqual(i.end, at(3))
        self.assertEqual(i.duration, timedelta(hours=2))

    def test_is_frozen(self) -> None:
        i = iv(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            i.start = at(0)  # type: ignore[misc]

    def test_non_utc_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        i = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), at(2))
        self.assertEqual(i.start.utcoffset(), timedelta(0))
        self.assertEqual(i.start, at(1))
        self.assertEqual(i.duration, timedelta(hours=1))

    def test_equal_instants_in_different_zones_compare_equal(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), at(4))
        self.assertEqual(a, iv(1, 4))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2026, 1, 1, 1))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 3600)  # type: ignore[arg-type]

    def test_rejects_none_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), None)  # type: ignore[arg-type]

    def test_out_of_range_offset_is_value_error_not_overflow(self) -> None:
        far_east = timezone(timedelta(hours=23, minutes=59))
        lowest = datetime(1, 1, 1, 0, 0, tzinfo=far_east)
        with self.assertRaises(ValueError):
            Interval(lowest, datetime(9999, 1, 1, tzinfo=UTC))

    def test_contains_is_half_open(self) -> None:
        i = iv(1, 2)
        self.assertTrue(i.contains(at(1)))
        self.assertTrue(i.contains(at(1, 59)))
        self.assertFalse(i.contains(at(2)))
        self.assertFalse(i.contains(at(0, 59)))

    def test_contains_rejects_naive_moment(self) -> None:
        with self.assertRaises(ValueError):
            iv(1, 2).contains(datetime(2026, 1, 1, 1))

    def test_contains_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            iv(1, 2).contains(3600)  # type: ignore[arg-type]

    def test_ordering_is_by_start_then_end(self) -> None:
        self.assertLess(iv(1, 2), iv(1, 3))
        self.assertLess(iv(0, 9), iv(1, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2)])), [(1, 2)])

    def test_disjoint_intervals_sorted(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(5, 6), iv(1, 2)])), [(1, 2), (5, 6)]
        )

    def test_overlapping_intervals_coalesce(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(1, 4), iv(3, 6)])), [(1, 6)]
        )

    def test_touching_half_open_intervals_coalesce(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)]
        )

    def test_nested_interval_absorbed(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(1, 10), iv(2, 3)])), [(1, 10)]
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(
            spans(merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)])), [(1, 2)]
        )

    def test_order_independent(self) -> None:
        items = [iv(7, 8), iv(1, 3), iv(2, 4), iv(9, 10), iv(4, 5)]
        self.assertEqual(
            merge_intervals(items), merge_intervals(list(reversed(items)))
        )
        self.assertEqual(spans(merge_intervals(items)), [(1, 5), (7, 8), (9, 10)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(
            spans(merge_intervals(iv(a, a + 1) for a in (0, 1, 5))),
            [(0, 2), (5, 6)],
        )

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_bytes_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]

    def test_rejects_tuple_record_instead_of_interval(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(at(1), at(2))])  # type: ignore[list-item]

    def test_rejects_list_record_that_would_break_set_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(1), at(2)]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap(self) -> None:
        self.assertEqual(
            spans(intersect_intervals([iv(0, 4)], [iv(2, 6)])), [(2, 4)]
        )

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), [])

    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), [])
        self.assertEqual(intersect_intervals([iv(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 12)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 3), (5, 6), (8, 9)])

    def test_is_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_contained_interval(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 10)], [iv(3, 4)])), [(3, 4)])

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            spans(intersect_intervals([iv(0, 2), iv(1, 5)], [iv(4, 8)])), [(4, 5)]
        )

    def test_rejects_wrong_type_in_either_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [(at(0), at(1))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals("ab", [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_remove_from_middle_splits(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)]
        )

    def test_remove_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 2)], [])), [(0, 2)])

    def test_remove_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(-1, 3)]), [])

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 2)]), [])

    def test_remove_from_start_and_end(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(0, 10)], [iv(0, 2), iv(8, 10)])),
            [(2, 8)],
        )

    def test_touching_removal_leaves_base_intact(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 2)], [iv(2, 4)])), [(0, 2)])
        self.assertEqual(spans(subtract_intervals([iv(2, 4)], [iv(0, 2)])), [(2, 4)])

    def test_multiple_base_and_cuts(self) -> None:
        base = [iv(0, 4), iv(6, 10)]
        cuts = [iv(1, 2), iv(3, 7), iv(9, 12)]
        self.assertEqual(
            spans(subtract_intervals(base, cuts)), [(0, 1), (2, 3), (7, 9)]
        )

    def test_cut_spanning_several_base_intervals(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(0, 2), iv(3, 5), iv(6, 8)], [iv(1, 7)])),
            [(0, 1), (7, 8)],
        )

    def test_result_is_disjoint_and_sorted(self) -> None:
        result = subtract_intervals([iv(0, 20)], [iv(2, 4), iv(3, 6), iv(10, 11)])
        self.assertEqual(spans(result), [(0, 2), (6, 10), (11, 20)])

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_empty_input_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_single_interval_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)]), [])

    def test_gaps_between_merged_intervals(self) -> None:
        self.assertEqual(
            spans(find_gaps([iv(0, 2), iv(5, 6), iv(9, 10)])), [(2, 5), (6, 9)]
        )

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)]), [])

    def test_overlaps_do_not_create_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(2, 5), iv(4, 6)]), [])

    def test_window_reports_leading_and_trailing_gaps(self) -> None:
        self.assertEqual(
            spans(find_gaps([iv(2, 4)], window=iv(0, 10))), [(0, 2), (4, 10)]
        )

    def test_window_with_no_intervals_is_one_gap(self) -> None:
        self.assertEqual(spans(find_gaps([], window=iv(1, 3))), [(1, 3)])

    def test_window_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 4)), [])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window=(at(0), at(1)))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), timedelta(hours=3))

    def test_exact_sub_second_precision(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([3600])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
