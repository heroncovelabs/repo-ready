import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_009 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


BASE = datetime(2024, 1, 1, tzinfo=UTC)


def ts(hour: int) -> datetime:
    return BASE + timedelta(hours=hour)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


class TestInterval(unittest.TestCase):
    def test_happy_path_and_duration(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.end, ts(3))
        self.assertEqual(item.duration, timedelta(hours=2))

    def test_normalises_offsets_to_utc(self) -> None:
        item = Interval(datetime(2024, 1, 1, 12, tzinfo=PLUS_TWO), ts(11))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.start, ts(10))
        self.assertEqual(item, Interval(ts(10), ts(11)))

    def test_rejects_empty_and_reversed_intervals(self) -> None:
        with self.assertRaises(ValueError):
            iv(2, 2)
        with self.assertRaises(ValueError):
            iv(3, 2)

    def test_rejects_naive_datetimes(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2024, 1, 1, 2))

    def test_rejects_wrong_types(self) -> None:
        for bad in (date(2024, 1, 1), "2024-01-01T00:00:00Z", 0, None, 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, ts(2))
                with self.assertRaises(TypeError):
                    Interval(ts(1), bad)

    def test_rejects_out_of_range_utc_conversion(self) -> None:
        low = datetime.min.replace(tzinfo=PLUS_TWO)
        with self.assertRaises(ValueError):
            Interval(low, ts(2))

    def test_overlaps(self) -> None:
        self.assertTrue(iv(1, 3).overlaps(iv(2, 4)))
        self.assertFalse(iv(1, 2).overlaps(iv(2, 3)))
        with self.assertRaises(TypeError):
            iv(1, 2).overlaps((ts(1), ts(2)))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_merges_overlapping_and_adjacent(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 4)]), (iv(1, 4),))
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_keeps_disjoint_sorted(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), (iv(1, 2), iv(5, 6)))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(3, 4)]), (iv(1, 10),))

    def test_deterministic_regardless_of_order(self) -> None:
        a = [iv(4, 5), iv(1, 3), iv(2, 4)]
        self.assertEqual(merge_intervals(a), merge_intervals(list(reversed(a))))
        self.assertEqual(merge_intervals(a), (iv(1, 5),))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_rejects_non_sequence_and_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))
        with self.assertRaises(TypeError):
            merge_intervals("abc")
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), (ts(3), ts(4))])
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1), ts(2)]])
        with self.assertRaises(TypeError):
            merge_intervals(None)


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(2, 6)]), (iv(2, 4),))

    def test_touching_intervals_have_no_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 10)]
        self.assertEqual(
            intersect_intervals(left, right), (iv(2, 3), iv(5, 6), iv(8, 9))
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals((), ()), ())

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [object()])


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_in_middle(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_removal_covers_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_removal_touching_edges_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), (iv(2, 4),))
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(4, 6)]), (iv(2, 4),))

    def test_multiple_removals_and_bases(self) -> None:
        base = [iv(0, 5), iv(7, 12)]
        removals = [iv(1, 2), iv(4, 8), iv(10, 11)]
        self.assertEqual(
            subtract_intervals(base, removals),
            (iv(0, 1), iv(2, 4), iv(8, 10), iv(11, 12)),
        )

    def test_no_removals(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], []), (iv(1, 2),))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], iv(1, 2))
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])


class TestFindGaps(unittest.TestCase):
    def test_gaps_within_window(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(5, 6)], iv(0, 8)),
            (iv(0, 2), iv(3, 5), iv(6, 8)),
        )

    def test_no_intervals_gives_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 4)), (iv(0, 4),))

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 4)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 4)), (iv(0, 4),))

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], (ts(0), ts(4)))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_sums(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)
        with self.assertRaises(TypeError):
            total_duration([ts(1)])


class TestInvariants(unittest.TestCase):
    def test_gaps_and_intersections_partition_window(self) -> None:
        window = iv(0, 24)
        items = [iv(1, 4), iv(3, 6), iv(10, 12), iv(20, 30)]
        covered = intersect_intervals([window], merge_intervals(items))
        gaps = find_gaps(items, window)
        self.assertEqual(
            total_duration(covered) + total_duration(gaps), window.duration
        )
        self.assertEqual(intersect_intervals(covered, gaps), ())


if __name__ == "__main__":
    unittest.main()
