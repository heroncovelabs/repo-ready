import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_069 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_non_utc_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        x = Interval(datetime(2024, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(x.start, at(0))
        self.assertEqual(x.start.utcoffset(), timedelta(0))

    def test_end_is_normalised_to_utc(self) -> None:
        minus_one = timezone(timedelta(hours=-1))
        x = Interval(at(0), datetime(2024, 1, 1, 1, tzinfo=minus_one))
        self.assertEqual(x.end, at(2))
        self.assertEqual(x.end.utcoffset(), timedelta(0))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_start_not_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2024-01-01", at(1))  # type: ignore[arg-type]

    def test_rejects_end_not_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 1.0)  # type: ignore[arg-type]

    def test_rejects_date_instead_of_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2024, 1, 1), at(1))  # type: ignore[arg-type]

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_out_of_range_timestamp(self) -> None:
        far_east = timezone(timedelta(hours=1))
        lo = datetime.min.replace(tzinfo=far_east)  # UTC would underflow
        with self.assertRaises(ValueError):
            Interval(lo, at(1))

    def test_is_frozen(self) -> None:
        x = iv(0, 1)
        with self.assertRaises(Exception):
            x.start = at(5)  # type: ignore[misc]

    def test_is_hashable_and_comparable(self) -> None:
        self.assertEqual(len({iv(0, 1), iv(0, 1)}), 1)
        self.assertLess(iv(0, 1), iv(1, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1)]), (iv(0, 1),))

    def test_disjoint_sorted_by_start(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1)]), (iv(0, 1), iv(5, 6))
        )

    def test_overlapping_merged(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_touching_half_open_intervals_coalesce(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_order_independent(self) -> None:
        a = [iv(4, 6), iv(0, 2), iv(1, 3), iv(8, 9)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))
        self.assertEqual(merge_intervals(a), (iv(0, 3), iv(4, 6), iv(8, 9)))

    def test_accepts_tuple(self) -> None:
        self.assertEqual(merge_intervals((iv(0, 1), iv(1, 2))), (iv(0, 2),))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(merge_intervals([iv(0, 1)]), tuple)

    def test_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_non_interval_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(1), at(2))])  # type: ignore[list-item]

    def test_rejects_list_record_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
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
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(3, 4)]), (iv(3, 4),))

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 2), iv(4, 8)]
        b = [iv(1, 5), iv(7, 9)]
        self.assertEqual(
            intersect_intervals(a, b), (iv(1, 2), iv(4, 5), iv(7, 8))
        )

    def test_unsorted_inputs_are_normalised(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(4, 6), iv(0, 2)], [iv(1, 5)]),
            (iv(1, 2), iv(4, 5)),
        )

    def test_rejects_wrong_first_type(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]

    def test_rejects_wrong_second_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [42])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_subtract_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), (iv(0, 2),))

    def test_subtract_from_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 2)]), ())

    def test_fully_covered_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 3)]), ())

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 4)]), (iv(0, 3), iv(4, 10))
        )

    def test_left_trim(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(-2, 2)]), (iv(2, 5),))

    def test_right_trim(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(4, 9)]), (iv(0, 4),))

    def test_touching_cut_leaves_original(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 3)]), (iv(0, 2),))

    def test_multiple_cuts(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(8, 12)]),
            (iv(0, 1), iv(2, 4), iv(5, 8)),
        )

    def test_cut_outside_is_ignored(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1)], [iv(5, 6)]), (iv(0, 1),))

    def test_multiple_first_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 2), iv(5, 9)], [iv(1, 6)]),
            (iv(0, 1), iv(6, 9)),
        )

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], "x")  # type: ignore[arg-type]

    def test_rejects_non_interval_in_second(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [(at(0), at(1))])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(-1, 6)], iv(0, 5)), ())

    def test_interior_gaps_reported_exactly(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(3, 4)], iv(0, 5)),
            (iv(0, 1), iv(2, 3), iv(4, 5)),
        )

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]

    def test_rejects_non_sequence_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(iv(0, 1), iv(0, 5))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_summed(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 4)]), timedelta(hours=2))

    def test_exact_microseconds(self) -> None:
        a = Interval(T0, T0 + timedelta(microseconds=1))
        b = Interval(T0 + timedelta(microseconds=1), T0 + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(5)  # type: ignore[arg-type]

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([{"start": T0}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
