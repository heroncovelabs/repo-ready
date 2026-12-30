import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_059 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
H = timedelta(hours=1)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_normalises_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 12, tzinfo=plus_two), at(11))
        self.assertEqual(item.start, at(10))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, H)

    def test_is_frozen(self) -> None:
        item = iv(1, 2)
        with self.assertRaises(FrozenInstanceError):
            item.start = at(0)  # type: ignore[misc]

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ["2026-01-01", 0, None, 1.5, True]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(2))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(1), bad)  # type: ignore[arg-type]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), at(2))
        with self.assertRaises(ValueError):
            Interval(at(1), datetime(2026, 1, 1, 2))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_utc_conversion_overflow(self) -> None:
        far_east = timezone(timedelta(hours=23))
        low = datetime.min.replace(tzinfo=far_east)
        with self.assertRaises(ValueError):
            Interval(low, at(1))

    def test_ordering_by_start_then_end(self) -> None:
        self.assertLess(iv(1, 2), iv(1, 3))
        self.assertLess(iv(1, 5), iv(2, 3))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(iter([])), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 4), iv(2, 3), iv(3, 6)]), (iv(1, 6),))

    def test_touching_intervals_join(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_gap_keeps_intervals_apart(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(1, 2)]), (iv(1, 2), iv(5, 6))
        )

    def test_order_independent_and_sorted(self) -> None:
        a = [iv(4, 5), iv(0, 1), iv(1, 2), iv(3, 4)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))
        self.assertEqual(merge_intervals(a), (iv(0, 2), iv(3, 5)))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(merge_intervals([iv(1, 2)]), tuple)

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("")
        with self.assertRaises(TypeError):
            merge_intervals(b"")

    def test_rejects_none_and_mapping_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals({iv(1, 2): 1})  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_non_interval_record(self) -> None:
        for bad in [(at(1), at(2)), [at(1), at(2)], None, "x", 3]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(1, 2), bad])  # type: ignore[list-item]

    def test_rejects_list_inside_input_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[iv(1, 2)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(3, 6)]), (iv(3, 4),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), (iv(2, 3),))

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 10)]
        self.assertEqual(
            intersect_intervals(a, b), (iv(2, 3), iv(5, 6), iv(8, 9))
        )

    def test_unsorted_and_overlapping_inputs(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(4, 6), iv(0, 2), iv(1, 5)], [iv(0, 10)]),
            (iv(0, 6),),
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2), "x"], [iv(1, 2)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], None)  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_cutters(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], []), (iv(1, 3),))

    def test_no_first(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 3)]), ())

    def test_full_cover(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())

    def test_split_in_middle(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_trim_start_and_end(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(0, 2)]), (iv(2, 5),))
        self.assertEqual(subtract_intervals([iv(0, 5)], [iv(4, 9)]), (iv(0, 4),))

    def test_touching_cutter_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), (iv(1, 2),))
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 1)]), (iv(1, 2),))

    def test_multiple_cutters_and_pieces(self) -> None:
        first = [iv(0, 4), iv(6, 10)]
        cutters = [iv(1, 2), iv(3, 7), iv(9, 12)]
        self.assertEqual(
            subtract_intervals(first, cutters),
            (iv(0, 1), iv(2, 3), iv(7, 9)),
        )

    def test_overlapping_cutters_do_not_double_subtract(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(1, 5), iv(3, 7)]),
            (iv(0, 1), iv(7, 10)),
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 4)), ())

    def test_reports_exact_gaps(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(3, 4)], iv(0, 6)),
            (iv(0, 1), iv(2, 3), iv(4, 6)),
        )

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(5)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(["x"], iv(0, 5))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_counts_overlaps_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), 5 * H)

    def test_touching_sums_exactly(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), 2 * H)

    def test_disjoint_sums(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 7)]), 3 * H)

    def test_microsecond_precision(self) -> None:
        a = Interval(at(0), at(0) + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([(at(0), at(1))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


class TestAlgebraicConsistency(unittest.TestCase):
    def test_partition_identity(self) -> None:
        a = [iv(0, 4), iv(6, 9)]
        b = [iv(2, 7)]
        inter = intersect_intervals(a, b)
        diff = subtract_intervals(a, b)
        self.assertEqual(
            total_duration(a), total_duration(inter) + total_duration(diff)
        )
        self.assertEqual(merge_intervals(list(inter) + list(diff)), merge_intervals(a))


if __name__ == "__main__":
    unittest.main()
