import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_109 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_valid_interval_exposes_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.start = at(5)  # type: ignore[misc]

    def test_non_utc_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2024, 1, 1, 2, 0, tzinfo=plus_two), at(1))
        self.assertEqual(item.start, T0)
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_equal_endpoints_rejected(self) -> None:
        with self.assertRaises(ValueError):
            iv(1, 1)

    def test_reversed_endpoints_rejected(self) -> None:
        with self.assertRaises(ValueError):
            iv(2, 1)

    def test_naive_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), at(1))

    def test_naive_end_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(0), datetime(2024, 1, 1, 1))

    def test_non_datetime_start_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2024-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]

    def test_non_datetime_end_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Interval(at(0), 3600)  # type: ignore[arg-type]

    def test_none_endpoint_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]

    def test_out_of_range_aware_datetime_rejected(self) -> None:
        far_east = timezone(timedelta(hours=5))
        with self.assertRaises(ValueError):
            Interval(datetime.min.replace(tzinfo=far_east), at(1))

    def test_date_is_not_accepted_as_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2024, 1, 1), at(1))  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_empty_generator_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals(x for x in []), ())

    def test_single_interval_unchanged(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1)]), (iv(0, 1),))

    def test_disjoint_sorted_by_start(self) -> None:
        self.assertEqual(
            merge_intervals([iv(5, 6), iv(0, 1), iv(2, 3)]),
            (iv(0, 1), iv(2, 3), iv(5, 6)),
        )

    def test_overlapping_are_combined(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_touching_chain_merges_fully(self) -> None:
        self.assertEqual(
            merge_intervals([iv(2, 3), iv(0, 1), iv(1, 2)]), (iv(0, 3),)
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_one_unit_gap_is_kept(self) -> None:
        cut = datetime(2024, 1, 1, 0, 0, 0, 1, tzinfo=UTC)
        first = Interval(T0, cut)
        second = Interval(cut + timedelta(microseconds=1), at(1))
        self.assertEqual(merge_intervals([first, second]), (first, second))

    def test_microsecond_boundary_touch_merges(self) -> None:
        mid = T0 + timedelta(microseconds=5)
        first = Interval(T0, mid)
        second = Interval(mid, mid + timedelta(microseconds=5))
        self.assertEqual(merge_intervals([second, first]), (Interval(T0, second.end),))

    def test_output_is_deterministic_regardless_of_order(self) -> None:
        items = [iv(4, 9), iv(0, 2), iv(1, 3), iv(8, 12)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))
        self.assertEqual(merge_intervals(items), (iv(0, 3), iv(4, 12)))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(merge_intervals(iter([iv(0, 1)])), (iv(0, 1),))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(merge_intervals([iv(0, 1)]), tuple)

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"ab")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_tuple_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(at(0), at(1))])  # type: ignore[list-item]

    def test_list_record_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]

    def test_none_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), None])  # type: ignore[list-item]

    def test_string_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(["2024-01-01/2024-01-02"])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_first_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())

    def test_empty_second_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())

    def test_both_empty_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 5)], [iv(3, 8)]), (iv(3, 5),))

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 4)]), (iv(2, 4),))

    def test_touching_intervals_have_empty_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(0, 4), iv(6, 10)], [iv(2, 7), iv(9, 12)])
        self.assertEqual(result, (iv(2, 4), iv(6, 7), iv(9, 10)))

    def test_inputs_are_merged_first(self) -> None:
        result = intersect_intervals([iv(0, 2), iv(1, 4)], [iv(3, 5)])
        self.assertEqual(result, (iv(3, 4),))

    def test_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]

    def test_bad_record_in_second_rejected(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [(at(0), at(1))])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_base_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_empty_removed_gives_base_merged(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(1, 3)], []), (iv(0, 3),))

    def test_no_overlap_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1)], [iv(2, 3)]), (iv(0, 1),))

    def test_touching_removed_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1)], [iv(1, 2)]), (iv(0, 1),))

    def test_full_cover_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(0, 10)]), ())

    def test_exact_match_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(2, 3)]), ())

    def test_cut_from_middle_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_cut_from_left_edge(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 4)]), (iv(4, 10),))

    def test_cut_from_right_edge(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(6, 10)]), (iv(0, 6),))

    def test_multiple_cuts(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 5), iv(8, 9)])
        self.assertEqual(result, (iv(0, 1), iv(2, 4), iv(5, 8), iv(9, 10)))

    def test_overlapping_cuts_are_merged(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(2, 5), iv(4, 7)])
        self.assertEqual(result, (iv(0, 2), iv(7, 10)))

    def test_removed_extends_beyond_base(self) -> None:
        result = subtract_intervals([iv(2, 4), iv(6, 8)], [iv(3, 7)])
        self.assertEqual(result, (iv(2, 3), iv(7, 8)))

    def test_one_microsecond_remains(self) -> None:
        one = timedelta(microseconds=1)
        result = subtract_intervals([iv(0, 1)], [Interval(T0 + one, at(1))])
        self.assertEqual(result, (Interval(T0, T0 + one),))

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], None)  # type: ignore[arg-type]

    def test_bad_record_in_removed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_whole_window_is_gap(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), (iv(0, 5),))

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(-1, 6)], iv(0, 5)), ())

    def test_gaps_between_intervals(self) -> None:
        result = find_gaps([iv(1, 2), iv(3, 4)], iv(0, 5))
        self.assertEqual(result, (iv(0, 1), iv(2, 3), iv(4, 5)))

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), ())

    def test_intervals_outside_window_ignored(self) -> None:
        self.assertEqual(find_gaps([iv(10, 12)], iv(0, 5)), (iv(0, 5),))

    def test_gap_at_window_end(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3)], iv(0, 5)), (iv(3, 5),))

    def test_window_must_be_interval(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (at(0), at(1)))  # type: ignore[arg-type]

    def test_none_window_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_none_intervals_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(None, iv(0, 1))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 4)]), timedelta(hours=4))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_duplicates_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(0, 1)]), timedelta(hours=1))

    def test_returns_timedelta(self) -> None:
        self.assertIsInstance(total_duration([iv(0, 1)]), timedelta)

    def test_bad_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([1])  # type: ignore[list-item]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


class TestGapInvariants(unittest.TestCase):
    def test_gaps_plus_covered_partition_window(self) -> None:
        window = iv(0, 24)
        covered = [iv(1, 4), iv(3, 6), iv(10, 11), iv(20, 30)]
        gaps = find_gaps(covered, window)
        inside = intersect_intervals(covered, [window])
        self.assertEqual(total_duration(gaps) + total_duration(inside), window.duration)

    def test_subtract_then_intersect_is_empty(self) -> None:
        base = [iv(0, 10), iv(20, 30)]
        removed = [iv(5, 25)]
        self.assertEqual(intersect_intervals(subtract_intervals(base, removed), removed), ())


if __name__ == "__main__":
    unittest.main()
