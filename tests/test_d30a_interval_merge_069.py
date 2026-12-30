import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_069 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def at(hour: int, minute: int = 0) -> datetime:
    return T0 + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_happy_path_and_duration(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.start, at(1))
        self.assertEqual(item.end, at(3))
        self.assertEqual(item.duration, timedelta(hours=2))

    def test_normalises_offsets_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 3, tzinfo=plus_two), at(2))
        self.assertEqual(item.start, at(1))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            iv(0, 1).start = at(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, datetime(2024, 1, 1).date()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, at(1))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(at(0), bad)  # type: ignore[arg-type]

    def test_rejects_offset_out_of_utc_range(self) -> None:
        far_east = timezone(timedelta(hours=14))
        with self.assertRaises(ValueError):
            Interval(datetime(1, 1, 1, tzinfo=far_east), at(1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_ordering_is_by_start_then_end(self) -> None:
        self.assertLess(iv(0, 5), iv(1, 2))
        self.assertLess(iv(0, 1), iv(0, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5), iv(1, 2)]), (iv(0, 5),))

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_disjoint_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)]),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(0, 2)]), (iv(0, 2),))

    def test_deterministic_regardless_of_order(self) -> None:
        a = [iv(0, 2), iv(1, 4), iv(6, 7)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))

    def test_accepts_generators(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_rejects_non_iterable_and_string_input(self) -> None:
        for bad in (None, 5, "abc", b"ab", {iv(0, 1): 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        for bad in ((0, 1), [at(0), at(1)], None, "x"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(0, 1), bad])  # type: ignore[list-item]

    def test_rejects_list_items_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 4)], [iv(2, 6)]), (iv(2, 4),))

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 10)]
        self.assertEqual(
            intersect_intervals(left, right), (iv(2, 3), iv(5, 6), iv(8, 9))
        )

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(3, 4)]), (iv(3, 4),))

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_empty_subtrahend_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(3, 4)], []), (iv(0, 2), iv(3, 4)))

    def test_cut_from_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10)))

    def test_cut_covering_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_touching_cut_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_cut_overlapping_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 6)], [iv(0, 3), iv(5, 9)]), (iv(3, 5),))

    def test_multiple_base_and_cuts(self) -> None:
        base = [iv(0, 4), iv(6, 10)]
        cuts = [iv(1, 2), iv(3, 7), iv(9, 12)]
        self.assertEqual(subtract_intervals(base, cuts), (iv(0, 1), iv(2, 3), iv(7, 9)))

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals("ab", [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6)),
            (iv(0, 1), iv(2, 4), iv(5, 6)),
        )

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(3, 6)], iv(1, 5)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_window_must_be_interval(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], (at(0), at(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], None)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(4, 6)]), timedelta(hours=3))

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(0, 1), 3])  # type: ignore[list-item]


class TestPartitionInvariants(unittest.TestCase):
    def test_intersection_plus_difference_equals_base(self) -> None:
        base = [iv(0, 10)]
        other = [iv(2, 4), iv(6, 12)]
        inside = intersect_intervals(base, other)
        outside = subtract_intervals(base, other)
        self.assertEqual(total_duration(inside) + total_duration(outside), total_duration(base))
        self.assertEqual(merge_intervals(inside + outside), (iv(0, 10),))


if __name__ == "__main__":
    unittest.main()
