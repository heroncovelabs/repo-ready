import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_219 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int, sm: int = 0, em: int = 0) -> Interval:
    return Interval(ts(start_hour, sm), ts(end_hour, em))


def pairs(spans: tuple[Interval, ...]) -> list[tuple[datetime, datetime]]:
    return [(s.start, s.end) for s in spans]


class TestIntervalConstruction(unittest.TestCase):
    def test_valid_interval_and_duration(self) -> None:
        span = iv(1, 3)
        self.assertEqual(span.duration, timedelta(hours=2))

    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        span = Interval(datetime(2026, 1, 1, 12, tzinfo=plus_two), ts(11))
        self.assertEqual(span.start, ts(10))
        self.assertEqual(span.start.utcoffset(), timedelta(0))
        self.assertEqual(span.duration, timedelta(hours=1))

    def test_is_frozen(self) -> None:
        span = iv(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            span.start = ts(0)  # type: ignore[misc]

    def test_equal_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), ts(1))

    def test_reversed_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), ts(2))
        with self.assertRaises(ValueError):
            Interval(ts(1), datetime(2026, 1, 1, 2))

    def test_non_datetime_bounds_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T01:00:00+00:00", ts(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(ts(1), None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(datetime(2026, 1, 1).date(), ts(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(1, 2)  # type: ignore[arg-type]

    def test_out_of_range_conversion_rejected(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        edge = datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
        with self.assertRaises(ValueError):
            Interval(edge, datetime(9999, 12, 31, tzinfo=minus_five))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval(self) -> None:
        self.assertEqual(pairs(merge_intervals([iv(1, 2)])), [(ts(1), ts(2))])

    def test_disjoint_sorted_output(self) -> None:
        result = merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])
        self.assertEqual(
            pairs(result), [(ts(1), ts(2)), (ts(3), ts(4)), (ts(5), ts(6))]
        )

    def test_overlapping_intervals_join(self) -> None:
        result = merge_intervals([iv(1, 4), iv(3, 6)])
        self.assertEqual(pairs(result), [(ts(1), ts(6))])

    def test_contained_interval_absorbed(self) -> None:
        result = merge_intervals([iv(1, 10), iv(2, 3), iv(4, 5)])
        self.assertEqual(pairs(result), [(ts(1), ts(10))])

    def test_touching_half_open_intervals_join(self) -> None:
        result = merge_intervals([iv(1, 2), iv(2, 3)])
        self.assertEqual(pairs(result), [(ts(1), ts(3))])

    def test_one_minute_gap_is_kept(self) -> None:
        result = merge_intervals([iv(1, 2), Interval(ts(2, 1), ts(3))])
        self.assertEqual(pairs(result), [(ts(1), ts(2)), (ts(2, 1), ts(3))])

    def test_duplicates_collapse(self) -> None:
        result = merge_intervals([iv(1, 2), iv(1, 2), iv(1, 2)])
        self.assertEqual(pairs(result), [(ts(1), ts(2))])

    def test_order_of_input_does_not_matter(self) -> None:
        items = [iv(1, 3), iv(2, 5), iv(7, 8), iv(0, 1)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_accepts_generator(self) -> None:
        result = merge_intervals(x for x in [iv(1, 2), iv(2, 3)])
        self.assertEqual(pairs(result), [(ts(1), ts(3))])

    def test_mixed_offsets_merge_by_instant(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        a = Interval(datetime(2026, 1, 1, 3, tzinfo=plus_one), ts(3))  # 02:00Z-03:00Z
        b = Interval(ts(1, 30), ts(2, 30))
        result = merge_intervals([a, b])
        self.assertEqual(pairs(result), [(ts(1, 30), ts(3))])

    def test_result_is_tuple_of_intervals(self) -> None:
        result = merge_intervals([iv(1, 2)])
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[0], Interval)

    def test_invalid_container_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]

    def test_invalid_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), (ts(3), ts(4))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1), ts(2)]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_overlap(self) -> None:
        result = intersect_intervals([iv(1, 5)], [iv(3, 8)])
        self.assertEqual(pairs(result), [(ts(3), ts(5))])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_contained(self) -> None:
        result = intersect_intervals([iv(0, 10)], [iv(2, 4)])
        self.assertEqual(pairs(result), [(ts(2), ts(4))])

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 12)]
        result = intersect_intervals(a, b)
        self.assertEqual(
            pairs(result), [(ts(2), ts(3)), (ts(5), ts(6)), (ts(8), ts(9))]
        )

    def test_symmetric(self) -> None:
        a = [iv(0, 3), iv(5, 9)]
        b = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [("a", "b")])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_minuend(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_empty_subtrahend_returns_merged(self) -> None:
        result = subtract_intervals([iv(1, 2), iv(2, 4)], [])
        self.assertEqual(pairs(result), [(ts(1), ts(4))])

    def test_disjoint_subtrahend_changes_nothing(self) -> None:
        result = subtract_intervals([iv(1, 2)], [iv(5, 6)])
        self.assertEqual(pairs(result), [(ts(1), ts(2))])

    def test_touching_subtrahend_changes_nothing(self) -> None:
        result = subtract_intervals([iv(1, 2)], [iv(2, 3)])
        self.assertEqual(pairs(result), [(ts(1), ts(2))])
        result = subtract_intervals([iv(1, 2)], [iv(0, 1)])
        self.assertEqual(pairs(result), [(ts(1), ts(2))])

    def test_full_cover_removes_all(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())

    def test_hole_splits_interval(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(3, 5)])
        self.assertEqual(pairs(result), [(ts(0), ts(3)), (ts(5), ts(10))])

    def test_trims_edges(self) -> None:
        result = subtract_intervals([iv(1, 5)], [iv(0, 2), iv(4, 9)])
        self.assertEqual(pairs(result), [(ts(2), ts(4))])

    def test_subtrahend_spanning_several_minuend_pieces(self) -> None:
        result = subtract_intervals([iv(0, 2), iv(3, 5), iv(6, 8)], [iv(1, 7)])
        self.assertEqual(pairs(result), [(ts(0), ts(1)), (ts(7), ts(8))])

    def test_subtrahend_pieces_not_lost_between_minuend_pieces(self) -> None:
        # The second minuend piece must still see a subtrahend that began
        # before the first minuend piece ended.
        result = subtract_intervals([iv(0, 4), iv(5, 9)], [iv(2, 7)])
        self.assertEqual(pairs(result), [(ts(0), ts(2)), (ts(7), ts(9))])

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_is_whole_window(self) -> None:
        result = find_gaps([], iv(0, 5))
        self.assertEqual(pairs(result), [(ts(0), ts(5))])

    def test_gaps_between_and_around(self) -> None:
        result = find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6))
        self.assertEqual(
            pairs(result), [(ts(0), ts(1)), (ts(2), ts(4)), (ts(5), ts(6))]
        )

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), ())

    def test_interval_outside_window_ignored(self) -> None:
        result = find_gaps([iv(10, 12)], iv(0, 5))
        self.assertEqual(pairs(result), [(ts(0), ts(5))])

    def test_adjacent_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), ())

    def test_minute_precision_gap(self) -> None:
        result = find_gaps([iv(0, 1)], Interval(ts(0), ts(1, 1)))
        self.assertEqual(pairs(result), [(ts(1), ts(1, 1))])

    def test_invalid_window_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], (ts(0), ts(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], None)  # type: ignore[arg-type]

    def test_invalid_intervals_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(None, iv(0, 1))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_disjoint_sum(self) -> None:
        self.assertEqual(
            total_duration([iv(0, 1), iv(5, 6, 30, 0)]),
            timedelta(hours=1, minutes=30),
        )

    def test_exact_microseconds(self) -> None:
        a = Interval(ts(0), ts(0) + timedelta(microseconds=1))
        b = Interval(ts(0), ts(0) + timedelta(microseconds=2))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=2))

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            total_duration([timedelta(hours=1)])  # type: ignore[list-item]


class TestAlgebraicProperties(unittest.TestCase):
    def test_partition_identity(self) -> None:
        # Covered time = intersection + remainder of a within b, exactly.
        a = [iv(0, 6), iv(8, 12)]
        b = [iv(3, 9)]
        inter = total_duration(intersect_intervals(a, b))
        only_a = total_duration(subtract_intervals(a, b))
        self.assertEqual(inter + only_a, total_duration(a))

    def test_gaps_and_merged_cover_window(self) -> None:
        items = [iv(1, 2), iv(3, 4), iv(3, 5)]
        window = iv(0, 6)
        covered = total_duration(intersect_intervals(items, [window]))
        gaps = total_duration(find_gaps(items, window))
        self.assertEqual(covered + gaps, window.duration)


if __name__ == "__main__":
    unittest.main()
