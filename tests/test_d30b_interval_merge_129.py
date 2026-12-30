import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_129 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
BASE = datetime(2024, 1, 1, tzinfo=UTC)


def ts(hour: int, minute: int = 0) -> datetime:
    return BASE + timedelta(hours=hour, minutes=minute)


def iv(a: int, b: int) -> Interval:
    """Interval from hour a to hour b on the base day."""
    return Interval(ts(a), ts(b))


class TestInterval(unittest.TestCase):
    def test_basic_fields_and_duration(self) -> None:
        span = iv(1, 3)
        self.assertEqual(span.start, ts(1))
        self.assertEqual(span.end, ts(3))
        self.assertEqual(span.duration, timedelta(hours=2))

    def test_non_utc_aware_offset_zero_is_normalized(self) -> None:
        zone = timezone(timedelta(0), "GMT")
        span = Interval(datetime(2024, 1, 1, 1, tzinfo=zone), datetime(2024, 1, 1, 2, tzinfo=zone))
        self.assertIs(span.start.tzinfo, UTC)
        self.assertEqual(span.start, ts(1))

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2024-01-01T00:00:00Z", ts(1))  # type: ignore[arg-type]

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(ts(0), None)  # type: ignore[arg-type]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, 0), ts(1))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(0), datetime(2024, 1, 1, 1))

    def test_rejects_non_zero_offset(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1, 0, tzinfo=plus_one), ts(1))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(2))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(3), ts(2))

    def test_is_frozen(self) -> None:
        span = iv(0, 1)
        with self.assertRaises(AttributeError):
            span.start = ts(5)  # type: ignore[misc]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_list(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])
        self.assertEqual(merge_intervals(iter([])), [])

    def test_single_interval_is_returned(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), [iv(1, 2)])

    def test_disjoint_intervals_stay_separate_and_sorted(self) -> None:
        self.assertEqual(merge_intervals([iv(5, 6), iv(1, 2)]), [iv(1, 2), iv(5, 6)])

    def test_overlapping_intervals_are_coalesced(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 4), iv(3, 6)]), [iv(1, 6)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(3, 4)]), [iv(1, 10)])

    def test_touching_half_open_intervals_are_coalesced(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), [iv(1, 3)])

    def test_one_hour_gap_is_not_coalesced(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(3, 4)]), [iv(1, 2), iv(3, 4)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_result_is_independent_of_input_order(self) -> None:
        items = [iv(7, 9), iv(0, 2), iv(1, 3), iv(8, 10), iv(4, 5)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(list(reversed(items))), expected)
        self.assertEqual(merge_intervals(sorted(items, key=lambda s: s.end)), expected)
        self.assertEqual(expected, [iv(0, 3), iv(4, 5), iv(7, 10)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(0, 1), iv(1, 2)]), [iv(0, 2)])

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("")

    def test_rejects_bytes_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"")

    def test_rejects_mapping_input_even_when_empty(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals({})

    def test_rejects_non_iterable_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_non_interval_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (ts(1), ts(2))])  # type: ignore[list-item]

    def test_rejects_list_element_without_crashing_on_hash(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[ts(0), ts(1)]])  # type: ignore[list-item]

    def test_rejects_none_element(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_either_side_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(0, 5)]), [])
        self.assertEqual(intersect_intervals([iv(0, 5)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_partial_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 4)], [iv(2, 6)]), [iv(2, 4)])

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), [iv(2, 3)])

    def test_touching_intervals_have_empty_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 2)], [iv(2, 4)]), [])

    def test_multiple_pieces(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(left, right), [iv(2, 3), iv(5, 6), iv(8, 9)])

    def test_is_symmetric(self) -> None:
        left = [iv(0, 3), iv(5, 9)]
        right = [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(right, left), intersect_intervals(left, right))

    def test_rejects_invalid_input_on_either_side(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals("ab", [iv(0, 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [1])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_subtract_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], []), [iv(0, 2)])

    def test_subtract_from_nothing(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 2)]), [])

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(0, 5)]), [])

    def test_exact_match_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(1, 2)]), [])

    def test_cut_in_middle_splits(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 5)]), [iv(0, 3), iv(5, 10)])

    def test_cut_at_start_leaves_tail(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 4)]), [iv(4, 10)])

    def test_cut_at_end_leaves_head(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(6, 10)]), [iv(0, 6)])

    def test_touching_cut_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), [iv(0, 2)])

    def test_many_cuts_across_many_spans(self) -> None:
        first = [iv(0, 4), iv(6, 10), iv(12, 14)]
        second = [iv(1, 2), iv(3, 7), iv(9, 13)]
        self.assertEqual(
            subtract_intervals(first, second),
            [iv(0, 1), iv(2, 3), iv(7, 9), iv(13, 14)],
        )

    def test_cut_spanning_multiple_spans(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 2), iv(3, 5), iv(6, 8)], [iv(1, 7)]),
            [iv(0, 1), iv(7, 8)],
        )

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 3), iv(2, 6)], [iv(4, 5)]), [iv(0, 4), iv(5, 6)])

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], {})
        with self.assertRaises(TypeError):
            subtract_intervals([object()], [iv(0, 1)])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_no_intervals_gap_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(0, 5)), [iv(0, 5)])

    def test_gaps_between_and_around_intervals(self) -> None:
        self.assertEqual(
            find_gaps([iv(1, 2), iv(4, 5)], iv(0, 6)),
            [iv(0, 1), iv(2, 4), iv(5, 6)],
        )

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), [])

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), [])

    def test_gap_boundaries_are_exact(self) -> None:
        gaps = find_gaps([iv(0, 1)], iv(0, 3))
        self.assertEqual(gaps[0].start, ts(1))
        self.assertEqual(gaps[0].end, ts(3))

    def test_minute_precision_is_exact(self) -> None:
        a = Interval(ts(0, 0), ts(0, 30))
        b = Interval(ts(0, 45), ts(1, 0))
        window = Interval(ts(0, 0), ts(1, 0))
        self.assertEqual(find_gaps([a, b], window), [Interval(ts(0, 30), ts(0, 45))])

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([], (ts(0), ts(1)))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([], None)  # type: ignore[arg-type]

    def test_rejects_invalid_intervals(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps(None, iv(0, 1))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_single_interval(self) -> None:
        self.assertEqual(total_duration([iv(1, 4)]), timedelta(hours=3))

    def test_overlaps_are_not_double_counted(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), timedelta(hours=6))

    def test_touching_intervals_sum_exactly(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_disjoint_intervals_sum(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 7)]), timedelta(hours=3))

    def test_sub_second_precision(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            total_duration(["x"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
