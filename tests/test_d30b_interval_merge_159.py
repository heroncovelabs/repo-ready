import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_159 import (
    Interval,
    gaps_between,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


def pairs(items: list[Interval]) -> list[tuple[int, int]]:
    return [(i.start.hour, i.end.hour) for i in items]


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_is_frozen(self) -> None:
        item = iv(1, 2)
        with self.assertRaises(FrozenInstanceError):
            item.start = ts(0)  # type: ignore[misc]

    def test_non_utc_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), ts(2))
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), ts(2))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2026, 1, 1, 2))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), ts(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_rejects_date_instead_of_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), ts(2))

    def test_rejects_string_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T01:00:00+00:00", ts(2))  # type: ignore[arg-type]

    def test_rejects_none_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(ts(1), None)  # type: ignore[arg-type]

    def test_rejects_out_of_range_utc_conversion(self) -> None:
        plus_fourteen = timezone(timedelta(hours=14))
        with self.assertRaises(ValueError):
            Interval(datetime(1, 1, 1, tzinfo=plus_fourteen), ts(2))

    def test_ordering_is_by_start_then_end(self) -> None:
        self.assertLess(iv(1, 2), iv(1, 3))
        self.assertLess(iv(1, 5), iv(2, 3))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_are_combined(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 4), iv(3, 6)])), [(1, 6)])

    def test_touching_are_combined(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_gap_is_kept(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2), iv(3, 4)])), [(1, 2), (3, 4)])

    def test_contained_interval_does_not_shrink(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 10), iv(2, 3)])), [(1, 10)])

    def test_unsorted_input_is_sorted(self) -> None:
        self.assertEqual(
            pairs(merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])),
            [(1, 2), (3, 4), (5, 6)],
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(pairs(merge_intervals(i for i in [iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_mixed_offsets_compare_by_instant(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_one), ts(2))  # 01:00-02:00 UTC
        b = Interval(ts(1), ts(3))
        self.assertEqual(pairs(merge_intervals([a, b])), [(1, 3)])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_single_interval_not_wrapped(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_list_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1), ts(2)]])  # type: ignore[list-item]

    def test_rejects_tuple_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(ts(1), ts(2))])  # type: ignore[list-item]

    def test_rejects_none_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(1, 4)], [iv(3, 6)])), [(3, 4)])

    def test_containment(self) -> None:
        self.assertEqual(pairs(intersect_intervals([iv(1, 10)], [iv(2, 3)])), [(2, 3)])

    def test_multiple_pieces(self) -> None:
        a = [iv(1, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 10)]
        self.assertEqual(pairs(intersect_intervals(a, b)), [(2, 3), (5, 6), (8, 9)])

    def test_inputs_need_not_be_merged(self) -> None:
        a = [iv(1, 3), iv(2, 4)]
        self.assertEqual(pairs(intersect_intervals(a, [iv(0, 10)])), [(1, 4)])

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], ["x"])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_removals(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(1, 4)], [])), [(1, 4)])

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 4)]), [])

    def test_remove_covers_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), [])

    def test_remove_splits_base(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(1, 6)], [iv(2, 3)])), [(1, 2), (3, 6)])

    def test_remove_trims_start_and_end(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(1, 4)], [iv(0, 2)])), [(2, 4)])
        self.assertEqual(pairs(subtract_intervals([iv(1, 4)], [iv(3, 9)])), [(1, 3)])

    def test_touching_removal_changes_nothing(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(1, 4)], [iv(4, 6)])), [(1, 4)])
        self.assertEqual(pairs(subtract_intervals([iv(1, 4)], [iv(0, 1)])), [(1, 4)])

    def test_disjoint_removal_changes_nothing(self) -> None:
        self.assertEqual(pairs(subtract_intervals([iv(1, 2)], [iv(5, 6)])), [(1, 2)])

    def test_multiple_base_and_removals(self) -> None:
        base = [iv(0, 4), iv(6, 10)]
        remove = [iv(1, 2), iv(3, 7), iv(9, 12)]
        self.assertEqual(pairs(subtract_intervals(base, remove)), [(0, 1), (2, 3), (7, 9)])

    def test_overlapping_removals_are_merged_first(self) -> None:
        self.assertEqual(
            pairs(subtract_intervals([iv(0, 10)], [iv(1, 4), iv(3, 6)])),
            [(0, 1), (6, 10)],
        )

    def test_rejects_bad_element_in_remove(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestGapsBetween(unittest.TestCase):
    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(gaps_between([], iv(0, 5)), [iv(0, 5)])

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(gaps_between([iv(0, 5)], iv(1, 4)), [])

    def test_gaps_inside_window(self) -> None:
        got = gaps_between([iv(1, 2), iv(3, 4)], iv(0, 6))
        self.assertEqual(pairs(got), [(0, 1), (2, 3), (4, 6)])

    def test_intervals_outside_window_are_ignored(self) -> None:
        got = gaps_between([iv(0, 1), iv(9, 10)], iv(2, 5))
        self.assertEqual(pairs(got), [(2, 5)])

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(gaps_between([iv(0, 2), iv(2, 4)], iv(0, 4)), [])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            gaps_between([], (ts(0), ts(1)))  # type: ignore[arg-type]

    def test_rejects_bad_intervals(self) -> None:
        with self.assertRaises(TypeError):
            gaps_between(["x"], iv(0, 1))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
