import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_119 import (
    Interval,
    IntervalError,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def ts(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


def spans(items) -> list[tuple[datetime, datetime]]:
    return [(i.start, i.end) for i in items]


class TestInterval(unittest.TestCase):
    def test_normalises_offset_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_two), datetime(2026, 1, 1, 3, tzinfo=plus_two))
        self.assertEqual(item.start, datetime(2026, 1, 1, 0, tzinfo=UTC))
        self.assertEqual(item.start.utcoffset(), timedelta(0))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_accepts_iso_strings_with_offset(self) -> None:
        item = Interval("2026-01-01T00:00:00Z", "2026-01-01T01:30:00+00:00")
        self.assertEqual(item, Interval(ts(0), ts(1, 30)))

    def test_is_frozen(self) -> None:
        item = iv(0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.start = ts(5)  # type: ignore[misc]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(datetime(2026, 1, 1), ts(1))
        with self.assertRaises(IntervalError):
            Interval(ts(0), datetime(2026, 1, 1, 1))

    def test_rejects_unparsable_string(self) -> None:
        with self.assertRaises(IntervalError):
            Interval("not-a-time", ts(1))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(ts(1), ts(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(ts(2), ts(1))

    def test_rejects_wrong_bound_type(self) -> None:
        with self.assertRaises(TypeError):
            Interval(ts(0), 3600)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(None, ts(1))  # type: ignore[arg-type]

    def test_rejects_timestamp_that_overflows_utc(self) -> None:
        ahead_of_utc = timezone(timedelta(hours=1))
        with self.assertRaises(IntervalError):
            Interval(datetime.min.replace(tzinfo=ahead_of_utc), ts(1))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(iter(())), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2)]), (iv(0, 2),))

    def test_overlapping_and_contained(self) -> None:
        result = merge_intervals([iv(0, 4), iv(2, 3), iv(3, 6)])
        self.assertEqual(spans(result), [(ts(0), ts(6))])

    def test_touching_intervals_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(0, 1), iv(1, 2)])), [(ts(0), ts(2))])

    def test_disjoint_intervals_stay_separate(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(5, 6), iv(0, 1)])), [(ts(0), ts(1)), (ts(5), ts(6))])

    def test_output_is_independent_of_input_order(self) -> None:
        items = [iv(7, 9), iv(0, 2), iv(1, 3), iv(8, 10), iv(4, 5)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(list(reversed(items))), expected)
        self.assertEqual(merge_intervals(sorted(items, key=lambda i: i.end)), expected)
        self.assertEqual(spans(expected), [(ts(0), ts(3)), (ts(4), ts(5)), (ts(7), ts(10))])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 1), iv(0, 1), iv(0, 1)]), (iv(0, 1),))

    def test_accepts_pairs_and_mixed_forms(self) -> None:
        result = merge_intervals([(ts(0), ts(2)), iv(1, 3), ("2026-01-01T03:00:00Z", "2026-01-01T04:00:00Z")])
        self.assertEqual(spans(result), [(ts(0), ts(4))])

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("2026-01-01")  # type: ignore[arg-type]

    def test_rejects_mapping_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals({"start": ts(0), "end": ts(1)})  # type: ignore[arg-type]

    def test_rejects_single_interval_not_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(0, 1))  # type: ignore[arg-type]

    def test_rejects_malformed_record_list_inside_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[ts(0), ts(1)]])  # type: ignore[list-item]

    def test_rejects_wrong_length_pair(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(ts(0),)])  # type: ignore[list-item]

    def test_rejects_non_interval_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([42])  # type: ignore[list-item]

    def test_rejects_empty_element_pair(self) -> None:
        with self.assertRaises(IntervalError):
            merge_intervals([(ts(1), ts(1))])

    def test_rejects_naive_element(self) -> None:
        with self.assertRaises(IntervalError):
            merge_intervals([(datetime(2026, 1, 1), ts(1))])


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 1)]), ())
        self.assertEqual(intersect_intervals([iv(0, 1)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 5)], [iv(3, 8)])), [(ts(3), ts(5))])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 1)], [iv(1, 2)]), ())

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(0, 3), iv(5, 9)], [iv(2, 6), iv(8, 12)])
        self.assertEqual(spans(result), [(ts(2), ts(3)), (ts(5), ts(6)), (ts(8), ts(9))])

    def test_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), (iv(2, 3),))

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], None)  # type: ignore[arg-type]

    def test_rejects_malformed_element(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], ["bad"])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 1)]), ())

    def test_empty_removals_returns_merged_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 1), iv(1, 2)], []), (iv(0, 2),))

    def test_removal_in_middle_splits(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(ts(0), ts(3)), (ts(5), ts(10))])

    def test_removal_covers_whole_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_removal_touching_boundaries_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), (iv(2, 4),))

    def test_removal_trims_edges(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 4)], [iv(-1, 1), iv(3, 9)])), [(ts(1), ts(3))])

    def test_many_removals_across_many_base_items(self) -> None:
        base = [iv(0, 4), iv(6, 10), iv(12, 14)]
        removals = [iv(1, 2), iv(3, 7), iv(9, 13)]
        result = subtract_intervals(base, removals)
        self.assertEqual(spans(result), [(ts(0), ts(1)), (ts(2), ts(3)), (ts(7), ts(9)), (ts(13), ts(14))])

    def test_overlapping_removals(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(1, 4), iv(3, 6)])), [(ts(0), ts(1)), (ts(6), ts(10))])

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_empty_without_window(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_single_interval_has_no_inner_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)]), ())

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(spans(find_gaps([iv(0, 1), iv(3, 4), iv(4, 5), iv(8, 9)])), [(ts(1), ts(3)), (ts(5), ts(8))])

    def test_adjacent_intervals_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), ())

    def test_window_reports_leading_and_trailing_gaps(self) -> None:
        result = find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8))
        self.assertEqual(spans(result), [(ts(0), ts(2)), (ts(3), ts(5)), (ts(6), ts(8))])

    def test_window_with_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], window=iv(1, 4)), (iv(1, 4),))

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 5)), ())

    def test_window_none_equals_no_window(self) -> None:
        items = [iv(0, 1), iv(3, 4)]
        self.assertEqual(find_gaps(items, window=None), find_gaps(items))

    def test_rejects_malformed_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], window=(ts(0),))  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            find_gaps([iv(0, 1)], window=(ts(2), ts(1)))

    def test_rejects_none_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(None)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(1, 3), iv(10, 11)]), timedelta(hours=4))

    def test_sub_second_precision_is_exact(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=1), BASE + timedelta(microseconds=3))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


class TestIdentities(unittest.TestCase):
    def test_subtract_then_intersect_is_empty_and_union_restores_base(self) -> None:
        base = [iv(0, 10)]
        cuts = [iv(2, 4), iv(6, 7)]
        pieces = subtract_intervals(base, cuts)
        self.assertEqual(intersect_intervals(pieces, cuts), ())
        self.assertEqual(merge_intervals(list(pieces) + cuts), (iv(0, 10),))
        self.assertEqual(total_duration(pieces) + total_duration(cuts), timedelta(hours=10))


if __name__ == "__main__":
    unittest.main()
