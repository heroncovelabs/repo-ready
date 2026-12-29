import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_249 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


class TestInterval(unittest.TestCase):
    def test_basic_fields_and_duration(self) -> None:
        item = iv(1, 3)
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.end, ts(3))
        self.assertEqual(item.duration, timedelta(hours=2))

    def test_non_utc_offsets_are_normalized_to_utc(self) -> None:
        item = Interval(
            datetime(2024, 1, 1, 3, 0, tzinfo=PLUS_TWO),
            datetime(2024, 1, 1, 5, 0, tzinfo=PLUS_TWO),
        )
        self.assertEqual(item, iv(1, 3))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_rejects_naive_datetimes(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2024, 1, 1, 2))

    def test_rejects_non_datetime_endpoints(self) -> None:
        for bad in ("2024-01-01", 0, None, 1.5, datetime(2024, 1, 1).date()):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    Interval(bad, ts(2))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    Interval(ts(1), bad)  # type: ignore[arg-type]

    def test_rejects_empty_and_reversed_intervals(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(3), ts(2))

    def test_rejects_timestamps_outside_utc_range(self) -> None:
        early = datetime(1, 1, 1, tzinfo=PLUS_TWO)
        with self.assertRaises(ValueError):
            Interval(early, ts(2))

    def test_is_frozen(self) -> None:
        item = iv(1, 2)
        with self.assertRaises(AttributeError):
            item.start = ts(0)  # type: ignore[misc]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])
        self.assertEqual(merge_intervals(iter([])), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_are_combined(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), [iv(1, 5)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3)]), [iv(1, 10)])

    def test_touching_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_disjoint_intervals_stay_separate_and_sorted(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)]),
            [iv(1, 2), iv(3, 4), iv(5, 6)],
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_output_independent_of_input_order(self) -> None:
        items = [iv(4, 8), iv(0, 2), iv(1, 3), iv(9, 10)]
        self.assertEqual(
            merge_intervals(items), merge_intervals(list(reversed(items)))
        )

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_non_interval_records(self) -> None:
        for bad in ((ts(1), ts(2)), [ts(1), ts(2)], None, "x", {"start": 1}):
            with self.subTest(record=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(1, 2), bad])  # type: ignore[list-item]

    def test_rejects_list_records_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1), ts(2)]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(3, 6)]), [iv(3, 4)])

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), [iv(2, 3)])

    def test_touching_endpoints_do_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 12)]
        self.assertEqual(
            intersect_intervals(left, right), [iv(2, 3), iv(5, 6), iv(8, 9)]
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_removals_returns_merged_base(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 2), iv(2, 4)], []), [iv(1, 4)]
        )

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])

    def test_removal_in_middle_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), [iv(0, 3), iv(5, 10)]
        )

    def test_removal_covering_base_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), [])

    def test_removal_at_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 2)]), [iv(2, 10)])
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(8, 10)]), [iv(0, 8)])

    def test_touching_removal_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), [iv(0, 2)])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2)]), [iv(2, 4)])

    def test_multiple_removals_across_multiple_bases(self) -> None:
        base = [iv(0, 5), iv(7, 12)]
        removals = [iv(1, 2), iv(4, 8), iv(10, 11)]
        self.assertEqual(
            subtract_intervals(base, removals),
            [iv(0, 1), iv(2, 4), iv(8, 10), iv(11, 12)],
        )

    def test_rejects_bad_removal_record(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [(ts(0), ts(1))])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_empty_input_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_single_interval_has_no_internal_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2)]), [])

    def test_gaps_between_merged_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(0, 1), iv(3, 4), iv(6, 7)]),
            [iv(1, 3), iv(4, 6)],
        )

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), [])

    def test_overlaps_do_not_create_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(2, 5), iv(9, 10)]), [iv(5, 9)])

    def test_window_reports_leading_trailing_and_internal_gaps(self) -> None:
        gaps = find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8))
        self.assertEqual(gaps, [iv(0, 2), iv(3, 5), iv(6, 8)])

    def test_window_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 5)), [])

    def test_window_with_no_intervals_is_one_gap(self) -> None:
        self.assertEqual(find_gaps([], window=iv(1, 4)), [iv(1, 4)])

    def test_window_must_be_interval_or_none(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window=(ts(0), ts(2)))  # type: ignore[arg-type]

    def test_window_none_is_same_as_not_given(self) -> None:
        items = [iv(0, 1), iv(3, 4)]
        self.assertEqual(find_gaps(items, window=None), find_gaps(items))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(
            total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3)
        )

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_intervals_sum_correctly(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([42])  # type: ignore[list-item]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        items = [iv(5, 7), iv(0, 2), iv(1, 3)]
        first = (merge_intervals(items), find_gaps(items), total_duration(items))
        second = (merge_intervals(items), find_gaps(items), total_duration(items))
        self.assertEqual(first, second)
        self.assertEqual(items, [iv(5, 7), iv(0, 2), iv(1, 3)])

    def test_intersect_and_subtract_are_complementary(self) -> None:
        base = [iv(0, 10)]
        cut = [iv(2, 4), iv(6, 7)]
        inside = intersect_intervals(base, cut)
        outside = subtract_intervals(base, cut)
        self.assertEqual(
            total_duration(inside) + total_duration(outside), timedelta(hours=10)
        )


if __name__ == "__main__":
    unittest.main()
