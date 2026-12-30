import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone, tzinfo

from repo_ready.d30b_interval_merge_019 import (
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


class TestInterval(unittest.TestCase):
    def test_bounds_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_two), at(2))
        self.assertEqual(item.start, at(1))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(FrozenInstanceError):
            item.start = at(5)  # type: ignore[misc]

    def test_equal_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_reversed_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_naive_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_naive_end_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2026, 1, 1, 1))

    def test_tzinfo_without_offset_rejected(self) -> None:
        class NoOffset(tzinfo):
            def utcoffset(self, dt):  # type: ignore[override]
                return None

            def dst(self, dt):  # type: ignore[override]
                return None

        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, tzinfo=NoOffset()), at(1))

    def test_start_must_be_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00+00:00", at(1))  # type: ignore[arg-type]

    def test_end_must_be_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), None)  # type: ignore[arg-type]

    def test_date_is_not_a_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), datetime(2026, 1, 2).date())  # type: ignore[arg-type]

    def test_out_of_range_utc_conversion_is_value_error(self) -> None:
        minimum = datetime.min.replace(tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaises(ValueError):
            Interval(minimum, at(1))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1)]), (iv(0, 1),))

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(0, 1)]), (iv(0, 1), iv(5, 6)))

    def test_overlapping_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_touching_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(2, 4)]), (iv(0, 4),))

    def test_one_instant_gap_is_kept(self) -> None:
        a = Interval(at(0), at(2))
        b = Interval(at(2, 1), at(4))
        self.assertEqual(merge_intervals([a, b]), (a, b))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_order_of_input_does_not_matter(self) -> None:
        items = [iv(4, 6), iv(0, 2), iv(1, 3), iv(8, 9)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))
        self.assertEqual(merge_intervals(items), (iv(0, 3), iv(4, 6), iv(8, 9)))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(merge_intervals(iter([iv(0, 1)])), (iv(0, 1),))

    def test_mixed_offsets_compare_exactly(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2026, 1, 1, 1, tzinfo=plus_one), at(1))  # 00:00Z-01:00Z
        b = Interval(at(0, 30), at(2))
        self.assertEqual(merge_intervals([a, b]), (iv(0, 2),))

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_rejects_single_interval_not_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_tuple_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(at(0), at(1))])  # type: ignore[list-item]

    def test_rejects_mapping_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([{"start": at(0), "end": at(1)}])  # type: ignore[list-item]

    def test_rejects_list_holding_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[iv(0, 1)]])  # type: ignore[list-item]

    def test_rejects_none_item(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(3, 8)]), (iv(3, 5),))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), ())

    def test_multiple_pieces(self) -> None:
        first = [iv(0, 4), iv(6, 10)]
        second = [iv(2, 7), iv(9, 12)]
        self.assertEqual(
            intersect_intervals(first, second), (iv(2, 4), iv(6, 7), iv(9, 10))
        )

    def test_overlaps_inside_one_side_are_merged_first(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2), iv(1, 5)], [iv(3, 4)]), (iv(3, 4),))

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]

    def test_rejects_bad_first_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(5, [iv(0, 1)])  # type: ignore[arg-type]

    def test_rejects_bad_second_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], 5)  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_cuts_returns_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], []), (iv(0, 4),))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 4)]), ())

    def test_cut_in_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10)))

    def test_cut_covering_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_cut_at_left_edge(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(0, 1)]), (iv(1, 4),))

    def test_cut_at_right_edge(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(3, 4)]), (iv(0, 3),))

    def test_touching_cut_removes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], [iv(4, 6)]), (iv(0, 4),))
        self.assertEqual(subtract_intervals([iv(4, 6)], [iv(0, 4)]), (iv(4, 6),))

    def test_several_cuts_across_several_base_pieces(self) -> None:
        base = [iv(0, 5), iv(7, 12)]
        cuts = [iv(1, 2), iv(4, 8), iv(10, 11)]
        self.assertEqual(
            subtract_intervals(base, cuts),
            (iv(0, 1), iv(2, 4), iv(8, 10), iv(11, 12)),
        )

    def test_cut_spanning_two_base_pieces(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 2), iv(3, 5)], [iv(1, 4)]),
            (iv(0, 1), iv(4, 5)),
        )

    def test_rejects_bad_base(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]

    def test_rejects_bad_removed(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [[0, 1]])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_empty_coverage_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 5)], iv(1, 4)), ())

    def test_gaps_between_and_around_coverage(self) -> None:
        cover = [iv(1, 2), iv(4, 5)]
        self.assertEqual(find_gaps(cover, iv(0, 6)), (iv(0, 1), iv(2, 4), iv(5, 6)))

    def test_touching_coverage_leaves_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), ())

    def test_one_instant_gap_is_reported_exactly(self) -> None:
        a = Interval(at(0), at(2))
        b = Interval(at(2, 1), at(4))
        self.assertEqual(find_gaps([a, b], iv(0, 4)), (Interval(at(2), at(2, 1)),))

    def test_coverage_outside_window_is_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 20)], iv(0, 5)), (iv(0, 5),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]

    def test_rejects_bad_coverage(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(0, 1))  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_single_interval(self) -> None:
        self.assertEqual(total_duration([iv(0, 2)]), timedelta(hours=2))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 4)]), timedelta(hours=2))

    def test_microsecond_precision_is_exact(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_element(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1.5])  # type: ignore[list-item]


class TestConsistency(unittest.TestCase):
    def test_gaps_plus_coverage_equals_window(self) -> None:
        window = iv(0, 24)
        cover = [iv(1, 3), iv(2, 6), iv(10, 11), iv(20, 30)]
        covered = intersect_intervals(cover, [window])
        gaps = find_gaps(cover, window)
        self.assertEqual(total_duration(covered) + total_duration(gaps), window.duration)

    def test_subtract_then_intersect_is_empty(self) -> None:
        a = [iv(0, 5), iv(8, 9)]
        b = [iv(2, 3)]
        self.assertEqual(intersect_intervals(subtract_intervals(a, b), b), ())


if __name__ == "__main__":
    unittest.main()
