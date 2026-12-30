import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_119 import (
    Interval,
    gap_intervals,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS2 = timezone(timedelta(hours=2))


def t(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(t(a), t(b))


def spans(intervals: list[Interval]) -> list[tuple[int, int]]:
    return [(x.start.hour, x.end.hour) for x in intervals]


class TestInterval(unittest.TestCase):
    def test_basic_construction_and_duration(self) -> None:
        x = iv(1, 3)
        self.assertEqual(x.duration, timedelta(hours=2))
        self.assertEqual(x.start, t(1))
        self.assertEqual(x.end, t(3))

    def test_is_frozen(self) -> None:
        x = iv(1, 2)
        with self.assertRaises(FrozenInstanceError):
            x.start = t(0)  # type: ignore[misc]

    def test_non_utc_aware_is_normalised_to_utc(self) -> None:
        x = Interval(datetime(2026, 1, 1, 3, tzinfo=PLUS2), datetime(2026, 1, 1, 4, tzinfo=PLUS2))
        self.assertEqual(x.start, t(1))
        self.assertEqual(x.end, t(2))
        self.assertIs(x.start.tzinfo, UTC)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), t(2))
        with self.assertRaises(ValueError):
            Interval(t(1), datetime(2026, 1, 1, 2))

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T01:00:00Z", t(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(t(1), 1700000000)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(None, t(2))  # type: ignore[arg-type]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(ValueError):
            Interval(t(1), t(1))
        with self.assertRaises(ValueError):
            Interval(t(2), t(1))

    def test_contains_is_half_open(self) -> None:
        x = iv(1, 2)
        self.assertTrue(x.contains(t(1)))
        self.assertTrue(x.contains(t(1, 59)))
        self.assertFalse(x.contains(t(2)))
        self.assertFalse(x.contains(t(0, 59)))

    def test_contains_rejects_naive(self) -> None:
        with self.assertRaises(ValueError):
            iv(1, 2).contains(datetime(2026, 1, 1, 1))

    def test_contains_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            iv(1, 2).contains("01:00")  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_disjoint_sorted_output(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(5, 6), iv(1, 2)])), [(1, 2), (5, 6)])

    def test_overlapping_are_joined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 4), iv(3, 6)])), [(1, 6)])

    def test_contained_interval_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(3, 4)])), [(1, 10)])

    def test_touching_intervals_are_joined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_one_microsecond_gap_is_not_joined(self) -> None:
        a = Interval(t(1), t(2))
        b = Interval(t(2) + timedelta(microseconds=1), t(3))
        self.assertEqual(merge_intervals([a, b]), [a, b])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_order_independent(self) -> None:
        items = [iv(7, 9), iv(1, 3), iv(2, 4), iv(8, 10)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))
        self.assertEqual(spans(merge_intervals(items)), [(1, 4), (7, 10)])

    def test_accepts_tuple_records(self) -> None:
        self.assertEqual(spans(merge_intervals([(t(1), t(2)), iv(2, 3)])), [(1, 3)])

    def test_does_not_mutate_input(self) -> None:
        items = [iv(5, 6), iv(1, 2)]
        merge_intervals(items)
        self.assertEqual(items, [iv(5, 6), iv(1, 2)])

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")  # type: ignore[arg-type]

    def test_rejects_malformed_record_types(self) -> None:
        for bad in (None, 3, "x", [t(1), t(2)], {"start": t(1), "end": t(2)}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    merge_intervals([iv(1, 2), bad])  # type: ignore[list-item]

    def test_rejects_tuple_with_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(t(1),)])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            merge_intervals([(t(1), t(2), t(3))])  # type: ignore[list-item]

    def test_rejects_tuple_with_bad_bounds(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(datetime(2026, 1, 1, 1), t(2))])
        with self.assertRaises(TypeError):
            merge_intervals([(1, t(2))])  # type: ignore[list-item]

    def test_rejects_nested_list_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[[t(1), t(2)]]])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_overlap(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 5)], [iv(3, 8)])), [(3, 5)])

    def test_touching_yields_nothing(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_containment(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 10)], [iv(2, 4)])), [(2, 4)])

    def test_multiple_pieces(self) -> None:
        a = [iv(1, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 4), (6, 7), (9, 10)])

    def test_symmetric(self) -> None:
        a = [iv(1, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [42])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_subtrahend_returns_merged_minuend(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2), iv(2, 3)], [])), [(1, 3)])

    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])

    def test_no_overlap_keeps_minuend(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2)], [iv(5, 6)])), [(1, 2)])

    def test_full_cover_removes_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), [])

    def test_hole_in_middle_splits(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 10)], [iv(3, 5)])), [(1, 3), (5, 10)])

    def test_trim_left_and_right(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 5)], [iv(0, 2)])), [(2, 5)])
        self.assertEqual(spans(subtract_intervals([iv(1, 5)], [iv(4, 9)])), [(1, 4)])

    def test_multiple_holes(self) -> None:
        got = subtract_intervals([iv(0, 12)], [iv(2, 3), iv(5, 6), iv(8, 9)])
        self.assertEqual(spans(got), [(0, 2), (3, 5), (6, 8), (9, 12)])

    def test_touching_subtrahend_removes_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [iv(3, 5)])), [(1, 3)])

    def test_overlapping_subtrahend_pieces(self) -> None:
        got = subtract_intervals([iv(0, 10)], [iv(2, 6), iv(4, 8)])
        self.assertEqual(spans(got), [(0, 2), (8, 10)])

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestGapIntervals(unittest.TestCase):
    def test_empty_without_window_has_no_gaps(self) -> None:
        self.assertEqual(gap_intervals([]), [])

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(spans(gap_intervals([iv(1, 2), iv(4, 5), iv(7, 8)])), [(2, 4), (5, 7)])

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(gap_intervals([iv(1, 2), iv(2, 3)]), [])

    def test_single_interval_no_gap(self) -> None:
        self.assertEqual(gap_intervals([iv(1, 2)]), [])

    def test_window_reports_leading_trailing_and_inner_gaps(self) -> None:
        got = gap_intervals([iv(2, 3), iv(5, 6)], window=iv(0, 8))
        self.assertEqual(spans(got), [(0, 2), (3, 5), (6, 8)])

    def test_window_fully_covered(self) -> None:
        self.assertEqual(gap_intervals([iv(0, 10)], window=iv(2, 4)), [])

    def test_window_with_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(spans(gap_intervals([], window=iv(1, 4))), [(1, 4)])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            gap_intervals([iv(1, 2)], window=(t(0), t(3)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            gap_intervals([iv(1, 2)], window="x")  # type: ignore[arg-type]

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            gap_intervals([None])  # type: ignore[list-item]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(4, 7)]), timedelta(hours=4))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 4), iv(2, 6), iv(10, 11)]), timedelta(hours=6))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(2, 3)]), timedelta(hours=2))

    def test_microsecond_precision(self) -> None:
        a = Interval(t(0), t(0) + timedelta(microseconds=1))
        b = Interval(t(0) + timedelta(microseconds=5), t(0) + timedelta(microseconds=7))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(1, 2), "x"])  # type: ignore[list-item]


class TestConsistency(unittest.TestCase):
    def test_partition_identity(self) -> None:
        # Within a window: intersection + gaps covers the window exactly once.
        items = [iv(1, 3), iv(5, 9), iv(8, 11)]
        window = iv(0, 12)
        inside = intersect_intervals(items, [window])
        gaps = gap_intervals(items, window=window)
        self.assertEqual(total_duration(inside) + total_duration(gaps), window.duration)
        self.assertEqual(intersect_intervals(inside, gaps), [])


if __name__ == "__main__":
    unittest.main()
