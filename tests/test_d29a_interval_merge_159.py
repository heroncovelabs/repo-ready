import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_159 import (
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
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


def spans(intervals: list[Interval]) -> list[tuple[int, int]]:
    """Compact view: (start hour, end hour) for whole-hour intervals."""
    return [(x.start.hour, x.end.hour) for x in intervals]


class TestInterval(unittest.TestCase):
    def test_bounds_are_stored_in_utc(self) -> None:
        local = Interval(datetime(2026, 1, 1, 12, tzinfo=PLUS_TWO), ts(11))
        self.assertEqual(local.start, ts(10))
        self.assertEqual(local.start.utcoffset(), timedelta(0))

    def test_duration(self) -> None:
        self.assertEqual(iv(1, 4).duration, timedelta(hours=3))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]

    def test_equal_instants_in_different_zones_are_equal(self) -> None:
        a = Interval(datetime(2026, 1, 1, 12, tzinfo=PLUS_TWO), ts(11))
        self.assertEqual(a, iv(10, 11))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(5), ts(5))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(6), ts(5))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), ts(2))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2026, 1, 1, 2))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", ts(2))  # type: ignore[arg-type]

    def test_rejects_date_instead_of_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), ts(2))  # type: ignore[arg-type]

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(ts(1), 5)  # type: ignore[arg-type]

    def test_rejects_none_bound(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, ts(2))  # type: ignore[arg-type]

    def test_rejects_bool_bound(self) -> None:
        with self.assertRaises(TypeError):
            Interval(True, ts(2))  # type: ignore[arg-type]

    def test_rejects_out_of_range_utc_conversion(self) -> None:
        low = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(low, ts(2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_empty_generator(self) -> None:
        self.assertEqual(merge_intervals(x for x in []), [])

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_overlapping_intervals_join(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 3), iv(2, 5)])), [(1, 5)])

    def test_touching_intervals_join(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_gap_keeps_intervals_apart(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(3, 4)])), [(1, 2), (3, 4)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(3, 4)])), [(1, 10)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        a = merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])
        b = merge_intervals([iv(1, 2), iv(3, 4), iv(5, 6)])
        self.assertEqual(a, b)
        self.assertEqual(spans(a), [(1, 2), (3, 4), (5, 6)])

    def test_mixed_offsets_merge_by_instant(self) -> None:
        local = Interval(datetime(2026, 1, 1, 12, tzinfo=PLUS_TWO), ts(11))
        self.assertEqual(spans(merge_intervals([iv(9, 10), local])), [(9, 11)])

    def test_accepts_generator_once(self) -> None:
        self.assertEqual(spans(merge_intervals(iv(i, i + 1) for i in range(3))), [(0, 3)])

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("ab")  # type: ignore[arg-type]

    def test_rejects_bytes_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"")  # type: ignore[arg-type]

    def test_rejects_single_interval_not_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))  # type: ignore[arg-type]

    def test_rejects_none_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_tuple_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(ts(1), ts(2))])  # type: ignore[list-item]

    def test_rejects_list_record_that_would_break_set(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1), ts(2)]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]

    def test_rejects_dict_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([{"start": ts(1), "end": ts(2)}])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_does_not_modify_input_list(self) -> None:
        items = [iv(3, 4), iv(1, 2)]
        merge_intervals(items)
        self.assertEqual(items, [iv(3, 4), iv(1, 2)])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 5)], [iv(3, 8)])), [(3, 5)])

    def test_disjoint_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(3, 4)]), [])

    def test_touching_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_first_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])

    def test_empty_second_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 4), (6, 7), (9, 10)])

    def test_containment(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 10)], [iv(2, 3)])), [(2, 3)])

    def test_rejects_bad_record_in_second(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [[ts(1), ts(2)]])  # type: ignore[list-item]

    def test_rejects_string_first(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals("x", [iv(1, 2)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)])

    def test_cut_from_start(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(0, 4)])), [(4, 10)])

    def test_cut_from_end(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(6, 10)])), [(0, 6)])

    def test_full_cover_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), [])

    def test_disjoint_leaves_first_unchanged(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), [iv(0, 2)])

    def test_touching_leaves_first_unchanged(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), [iv(0, 2)])

    def test_empty_second_leaves_first(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), [iv(0, 2)])

    def test_empty_first_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 2)]), [])

    def test_many_cuts(self) -> None:
        a = [iv(0, 20)]
        b = [iv(1, 2), iv(4, 5), iv(5, 6), iv(10, 12), iv(19, 23)]
        self.assertEqual(
            spans(subtract_intervals(a, b)), [(0, 1), (2, 4), (6, 10), (12, 19)]
        )

    def test_several_first_intervals_with_shared_cut(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6)]
        self.assertEqual(spans(subtract_intervals(a, b)), [(0, 2), (6, 9)])

    def test_result_is_canonical(self) -> None:
        a = [iv(0, 5), iv(3, 8)]
        b = [iv(2, 3)]
        result = subtract_intervals(a, b)
        self.assertEqual(spans(result), [(0, 2), (3, 8)])
        self.assertEqual(result, merge_intervals(result))

    def test_rejects_non_interval_record(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 2)], [("a", "b")])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gives_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), [iv(0, 5)])

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 4)), [])

    def test_reports_exact_gaps_inside_window(self) -> None:
        got = find_gaps([iv(1, 2), iv(4, 6)], iv(0, 8))
        self.assertEqual(spans(got), [(0, 1), (2, 4), (6, 8)])

    def test_gaps_clipped_to_window(self) -> None:
        got = find_gaps([iv(0, 2), iv(7, 9)], iv(1, 8))
        self.assertEqual(spans(got), [(2, 7)])

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), [])

    def test_sub_hour_bounds_are_exact(self) -> None:
        window = Interval(ts(0, 0), ts(1, 0))
        got = find_gaps([Interval(ts(0, 10), ts(0, 20))], window)
        self.assertEqual(got, [Interval(ts(0, 0), ts(0, 10)), Interval(ts(0, 20), ts(1, 0))])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (ts(0), ts(1)))  # type: ignore[arg-type]

    def test_rejects_none_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(0, 1))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_overlaps_count_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counts_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_exact_microseconds(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        item = Interval(base, base + timedelta(microseconds=1))
        self.assertEqual(total_duration([item]), timedelta(microseconds=1))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1.5])  # type: ignore[list-item]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
