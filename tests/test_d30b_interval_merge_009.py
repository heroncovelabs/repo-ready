import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_009 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)


def dt(hour: int, minute: int = 0, day: int = 1) -> datetime:
    return datetime(2024, 1, day, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(dt(start_hour), dt(end_hour))


class TestInterval(unittest.TestCase):
    def test_valid_interval_and_duration(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.start, dt(1))
        self.assertEqual(item.end, dt(3))
        self.assertEqual(item.duration, timedelta(hours=2))

    def test_normalises_offset_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 12, tzinfo=plus_two), dt(11))
        self.assertEqual(item.start, dt(10))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_rejects_non_datetime_bounds(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, [dt(1)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, dt(5))
                with self.assertRaises(TypeError):
                    Interval(dt(1), bad)

    def test_rejects_naive_datetimes(self) -> None:
        naive = datetime(2024, 1, 1, 1)
        with self.assertRaises(ValueError):
            Interval(naive, dt(2))
        with self.assertRaises(ValueError):
            Interval(dt(1), naive)

    def test_rejects_empty_and_reversed_intervals(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(2), dt(2))
        with self.assertRaises(ValueError):
            Interval(dt(3), dt(2))

    def test_rejects_bounds_not_representable_in_utc(self) -> None:
        far_east = timezone(timedelta(hours=14))
        with self.assertRaises(ValueError):
            Interval(datetime.min.replace(tzinfo=far_east), datetime.max.replace(tzinfo=UTC))

    def test_is_frozen(self) -> None:
        item = iv(1, 2)
        with self.assertRaises(AttributeError):
            item.start = dt(0)  # type: ignore[misc]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_intervals_combine(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 4), iv(3, 6)]), [iv(1, 6)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(3, 4)]), [iv(1, 10)])

    def test_touching_intervals_are_merged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_disjoint_intervals_are_kept_separate(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), [iv(1, 2), iv(5, 6)])

    def test_order_independent(self) -> None:
        items = [iv(7, 9), iv(1, 3), iv(2, 4), iv(8, 12)]
        expected = [iv(1, 4), iv(7, 12)]
        self.assertEqual(merge_intervals(items), expected)
        self.assertEqual(merge_intervals(list(reversed(items))), expected)

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(i, i + 1) for i in range(3)), [iv(0, 3)])

    def test_rejects_non_iterable(self) -> None:
        for bad in (None, 5, iv(1, 2)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals(bad)

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")

    def test_rejects_non_interval_items(self) -> None:
        for bad in ((dt(1), dt(2)), [1, 2], [None], [[dt(1), dt(2)]], [{"start": 1}]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(0, 1), bad])


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 5)], [iv(3, 8)]), [iv(3, 5)])

    def test_touching_intervals_have_empty_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 4)]), [iv(2, 4)])

    def test_multiple_pieces(self) -> None:
        left = [iv(1, 4), iv(6, 10)]
        right = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(left, right), [iv(2, 4), iv(6, 7), iv(9, 10)])

    def test_is_symmetric(self) -> None:
        left = [iv(1, 4), iv(6, 10)]
        right = [iv(2, 7)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [(dt(1), dt(2))])


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])

    def test_empty_remove_returns_merged_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2), iv(2, 4)], []), [iv(1, 4)])

    def test_no_overlap_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(5, 6)]), [iv(1, 2)])

    def test_touching_removal_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), [iv(1, 2)])
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 1)]), [iv(1, 2)])

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), [])

    def test_middle_cut_splits_interval(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 10)], [iv(3, 5)]), [iv(1, 3), iv(5, 10)])

    def test_trim_left_and_right(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(0, 2)]), [iv(2, 5)])
        self.assertEqual(subtract_intervals([iv(1, 5)], [iv(4, 9)]), [iv(1, 4)])

    def test_many_cuts(self) -> None:
        base = [iv(0, 10), iv(12, 20)]
        remove = [iv(1, 2), iv(4, 5), iv(9, 13), iv(19, 23)]
        self.assertEqual(
            subtract_intervals(base, remove),
            [iv(0, 1), iv(2, 4), iv(5, 9), iv(13, 19)],
        )

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], "x")
        with self.assertRaises(TypeError):
            subtract_intervals([1], [iv(1, 2)])


class TestFindGaps(unittest.TestCase):
    def test_gaps_within_window(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(5, 6)], iv(0, 8)),
            [iv(0, 2), iv(3, 5), iv(6, 8)],
        )

    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 4)), [iv(0, 4)])

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 4)), [])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 4)), [iv(0, 4)])

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], (dt(0), dt(3)))
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], None)


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)
        with self.assertRaises(TypeError):
            total_duration([timedelta(hours=1)])


class TestDeterminismAndInvariants(unittest.TestCase):
    def test_results_are_canonical_and_stable(self) -> None:
        a = [iv(5, 9), iv(0, 2), iv(1, 3), iv(9, 10)]
        b = [iv(1, 3), iv(9, 10), iv(5, 9), iv(0, 2)]
        self.assertEqual(merge_intervals(a), merge_intervals(b))
        for result in (merge_intervals(a), subtract_intervals(a, [iv(4, 6)])):
            for left, right in zip(result, result[1:]):
                self.assertLess(left.end, right.start)

    def test_subtract_then_intersect_partitions_base(self) -> None:
        base = [iv(0, 10)]
        cut = [iv(3, 4), iv(7, 12)]
        pieces = subtract_intervals(base, cut) + intersect_intervals(base, cut)
        self.assertEqual(total_duration(pieces), timedelta(hours=10))


if __name__ == "__main__":
    unittest.main()
