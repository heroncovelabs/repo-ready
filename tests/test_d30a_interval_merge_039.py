import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_039 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def iv(a: float, b: float) -> Interval:
    return Interval(at(a), at(b))


def spans(intervals) -> list[tuple[float, float]]:
    return [((x.start - T0) / timedelta(hours=1), (x.end - T0) / timedelta(hours=1)) for x in intervals]


class TestInterval(unittest.TestCase):
    def test_normalises_offsets_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Interval(datetime(2026, 1, 1, 12, tzinfo=plus_two), at(11))
        self.assertEqual(a.start.utcoffset(), timedelta(0))
        self.assertEqual(a.start, at(10))
        self.assertEqual(a, Interval(at(10), at(11)))

    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_contains_is_half_open(self) -> None:
        a = iv(1, 2)
        self.assertTrue(a.contains(at(1)))
        self.assertFalse(a.contains(at(2)))
        self.assertFalse(a.contains(at(0.5)))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            iv(1, 2).start = at(0)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), 5)  # type: ignore[arg-type]

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_out_of_range_utc_conversion(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        low = datetime.min.replace(tzinfo=plus_one)
        with self.assertRaises(ValueError):
            Interval(low, at(1))

    def test_contains_rejects_naive_instant(self) -> None:
        with self.assertRaises(ValueError):
            iv(0, 1).contains(datetime(2026, 1, 1))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_are_joined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(3, 5), iv(1, 4)])), [(1, 5)])

    def test_touching_are_joined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_gap_is_kept(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(3, 4)])), [(1, 2), (3, 4)])

    def test_contained_interval_does_not_shrink(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(2, 3)])), [(1, 10)])

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        a = merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])
        b = merge_intervals([iv(3, 4), iv(5, 6), iv(1, 2)])
        self.assertEqual(a, b)
        self.assertEqual(spans(a), [(1, 2), (3, 4), (5, 6)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_accepts_pairs_and_generators(self) -> None:
        result = merge_intervals((pair for pair in [(at(1), at(2)), [at(2), at(3)]]))
        self.assertEqual(spans(result), [(1, 3)])

    def test_rejects_string_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_non_pair_item_type(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([42])
        with self.assertRaises(TypeError):
            merge_intervals(["ab"])

    def test_rejects_pair_with_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(at(1),)])
        with self.assertRaises(ValueError):
            merge_intervals([(at(1), at(2), at(3))])

    def test_rejects_malformed_pair_values(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(datetime(2026, 1, 1), at(2))])
        with self.assertRaises(TypeError):
            merge_intervals([(None, at(2))])
        with self.assertRaises(ValueError):
            merge_intervals([(at(2), at(1))])

    def test_error_names_the_bad_index(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            merge_intervals([iv(1, 2), (at(3), at(3))])
        self.assertIn("#1", str(ctx.exception))

    def test_nested_list_record_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[[1, 2], 3]])


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 4)], [iv(3, 6)])), [(3, 4)])

    def test_touching_gives_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 10)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 3), (5, 6), (8, 9)])

    def test_is_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 10)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_identical_inputs(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 2)], [iv(1, 2)])), [(1, 2)])

    def test_rejects_malformed_second_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], 7)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            intersect_intervals([iv(1, 2)], [(at(2), at(1))])


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_empty_remove_returns_merged_base(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2), iv(2, 4)], [])), [(1, 4)])

    def test_no_overlap(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2)], [iv(3, 4)])), [(1, 2)])

    def test_touching_removes_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2)], [iv(2, 3)])), [(1, 2)])

    def test_splits_in_the_middle(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)])

    def test_full_cover_leaves_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(0, 10)]), ())

    def test_trims_edges(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 5)], [iv(-1, 1), iv(4, 9)])), [(1, 4)])

    def test_multiple_cuts(self) -> None:
        base = [iv(0, 10)]
        cuts = [iv(1, 2), iv(4, 5), iv(7, 8)]
        self.assertEqual(
            spans(subtract_intervals(base, cuts)),
            [(0, 1), (2, 4), (5, 7), (8, 10)],
        )

    def test_overlapping_cuts_are_merged_first(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(0, 10)], [iv(1, 4), iv(3, 6)])),
            [(0, 1), (6, 10)],
        )

    def test_rejects_malformed_remove(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [None])


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_is_all_gap(self) -> None:
        self.assertEqual(spans(find_gaps([], iv(0, 5))), [(0, 5)])

    def test_reports_exact_gaps(self) -> None:
        gaps = find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6))
        self.assertEqual(spans(gaps), [(0, 1), (2, 4), (5, 6)])

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 3), iv(3, 6)], iv(1, 5)), ())

    def test_window_accepts_pair(self) -> None:
        self.assertEqual(spans(find_gaps([iv(1, 2)], (at(0), at(3)))), [(0, 1), (2, 3)])

    def test_intervals_outside_window_are_ignored(self) -> None:
        self.assertEqual(spans(find_gaps([iv(10, 20)], iv(0, 5))), [(0, 5)])

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], "window")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_gaps([], (at(1),))
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_rejects_bad_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([3], iv(0, 1))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(ValueError):
            total_duration([(at(2), at(1))])


class TestCrossFunctionInvariants(unittest.TestCase):
    def test_partition_of_window(self) -> None:
        items = [iv(1, 3), iv(2, 4), iv(6, 7)]
        window = iv(0, 10)
        covered = total_duration(intersect_intervals(items, [window]))
        gaps = total_duration(find_gaps(items, window))
        self.assertEqual(covered + gaps, window.duration)

    def test_subtract_then_intersect_is_empty(self) -> None:
        a = [iv(0, 5), iv(8, 9)]
        b = [iv(3, 8)]
        self.assertEqual(intersect_intervals(subtract_intervals(a, b), b), ())


if __name__ == "__main__":
    unittest.main()
