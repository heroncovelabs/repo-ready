import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_229 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS_ONE = timezone(timedelta(hours=1))


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


class TestIntervalConstruction(unittest.TestCase):
    def test_valid_interval_keeps_bounds(self) -> None:
        item = iv(1, 2)
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.end, ts(2))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_aware_non_utc_is_normalised_to_utc(self) -> None:
        item = Interval(
            datetime(2024, 1, 1, 2, 0, tzinfo=PLUS_ONE),
            datetime(2024, 1, 1, 3, 0, tzinfo=PLUS_ONE),
        )
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.end, ts(2))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, 1), ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2024, 1, 1, 2))

    def test_non_datetime_bounds_rejected(self) -> None:
        for bad in ("2024-01-01T01:00Z", 1700000000, None, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, ts(2))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(ts(1), bad)  # type: ignore[arg-type]

    def test_empty_interval_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), ts(1))

    def test_reversed_interval_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_one_microsecond_interval_allowed(self) -> None:
        start = ts(1)
        item = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(item.duration, timedelta(microseconds=1))

    def test_out_of_range_conversion_rejected(self) -> None:
        # 0001-01-01 00:30 at UTC+1 is 0000-12-31 23:30 UTC: out of range.
        edge = datetime(1, 1, 1, 0, 30, tzinfo=PLUS_ONE)
        with self.assertRaises(ValueError):
            Interval(edge, edge + timedelta(hours=2))

    def test_interval_is_frozen(self) -> None:
        item = iv(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.start = ts(0)  # type: ignore[misc]

    def test_overlaps_is_half_open(self) -> None:
        self.assertFalse(iv(1, 2).overlaps(iv(2, 3)))
        self.assertTrue(iv(1, 3).overlaps(iv(2, 4)))
        with self.assertRaises(TypeError):
            iv(1, 2).overlaps((ts(1), ts(2)))  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_list(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_intervals_join(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 4)]), [iv(1, 4)])

    def test_touching_intervals_join(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_gap_keeps_intervals_separate(self) -> None:
        self.assertEqual(
            merge_intervals([iv(1, 2), iv(3, 4)]), [iv(1, 2), iv(3, 4)]
        )

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3)]), [iv(1, 10)])

    def test_output_sorted_regardless_of_input_order(self) -> None:
        shuffled = [iv(5, 6), iv(1, 2), iv(3, 4), iv(1, 3)]
        self.assertEqual(
            merge_intervals(shuffled), [iv(1, 4), iv(5, 6)]
        )
        self.assertEqual(
            merge_intervals(list(reversed(shuffled))), merge_intervals(shuffled)
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(
            merge_intervals(x for x in [iv(1, 2), iv(2, 3)]), [iv(1, 3)]
        )

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_malformed_record_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), (ts(2), ts(3))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), [ts(2), ts(3)]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]

    def test_rejects_nested_list_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[iv(1, 2)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_overlap_produces_common_part(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(2, 6)]), [iv(2, 4)])

    def test_touching_produces_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(1, 5), iv(7, 9)], [iv(2, 3), iv(4, 8)])
        self.assertEqual(result, [iv(2, 3), iv(4, 5), iv(7, 8)])

    def test_is_symmetric(self) -> None:
        a = [iv(1, 5), iv(7, 9)]
        b = [iv(2, 3), iv(4, 8)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 2), iv(2, 3)], []), [iv(1, 3)]
        )

    def test_empty_minuend_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])

    def test_disjoint_leaves_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(5, 6)]), [iv(1, 2)])

    def test_touching_leaves_minuend(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(2, 3)]), [iv(1, 2)])

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), [])

    def test_exact_match_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], [iv(1, 4)]), [])

    def test_middle_cut_splits_in_two(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10)], [iv(3, 5)]), [iv(1, 3), iv(5, 10)]
        )

    def test_prefix_and_suffix_cuts(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 4)], [iv(1, 2)]), [iv(2, 4)])
        self.assertEqual(subtract_intervals([iv(1, 4)], [iv(3, 6)]), [iv(1, 3)])

    def test_many_cuts(self) -> None:
        result = subtract_intervals(
            [iv(0, 10)], [iv(1, 2), iv(2, 3), iv(5, 6), iv(9, 12)]
        )
        self.assertEqual(result, [iv(0, 1), iv(3, 5), iv(6, 9)])

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], ["not an interval"])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_is_entire_window(self) -> None:
        self.assertEqual(find_gaps([], iv(1, 5)), [iv(1, 5)])

    def test_gaps_between_and_around_intervals(self) -> None:
        gaps = find_gaps([iv(2, 3), iv(4, 5)], iv(1, 6))
        self.assertEqual(gaps, [iv(1, 2), iv(3, 4), iv(5, 6)])

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 4)), [])

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 20)], iv(1, 2)), [iv(1, 2)])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], (ts(1), ts(2)))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(
            total_duration([iv(1, 3), iv(2, 4)]), timedelta(hours=3)
        )

    def test_disjoint_sums(self) -> None:
        self.assertEqual(
            total_duration([iv(1, 2), iv(5, 8)]), timedelta(hours=4)
        )

    def test_microsecond_precision_exact(self) -> None:
        start = ts(0)
        item = Interval(start, start + timedelta(microseconds=7))
        self.assertEqual(total_duration([item]), timedelta(microseconds=7))

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(1, 2), 3])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
