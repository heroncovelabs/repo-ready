import dataclasses
import unittest
from datetime import datetime, timedelta, timezone, tzinfo

from repo_ready.d30b_interval_merge_079 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def dt(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(dt(start_hour), dt(end_hour))


def spans(intervals) -> list[tuple[int, int]]:
    """Render intervals as (start_hour, end_hour) for compact assertions."""
    return [(i.start.hour, i.end.hour) for i in intervals]


class TestInterval(unittest.TestCase):
    def test_holds_utc_endpoints(self) -> None:
        span = Interval(dt(1), dt(2))
        self.assertEqual(span.start, dt(1))
        self.assertEqual(span.end, dt(2))
        self.assertEqual(span.start.tzinfo, UTC)
        self.assertEqual(span.duration, timedelta(hours=1))

    def test_normalises_offset_to_utc(self) -> None:
        span = Interval(datetime(2026, 1, 1, 4, tzinfo=PLUS_TWO), dt(3))
        self.assertEqual(span.start, dt(2))
        self.assertEqual(span.start.utcoffset(), timedelta(0))

    def test_accepts_iso_strings_with_z_and_offset(self) -> None:
        span = Interval("2026-01-01T01:00:00Z", "2026-01-01T02:30:00+00:00")
        self.assertEqual(span.start, dt(1))
        self.assertEqual(span.end, datetime(2026, 1, 1, 2, 30, tzinfo=UTC))

    def test_is_frozen_and_hashable(self) -> None:
        span = iv(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            span.start = dt(0)  # type: ignore[misc]
        self.assertEqual({span, iv(1, 2)}, {iv(1, 2)})

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(1), dt(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(2), dt(1))

    def test_rejects_naive_start(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1), dt(2))

    def test_rejects_naive_end(self) -> None:
        with self.assertRaises(ValueError):
            Interval(dt(1), datetime(2026, 1, 1, 2))

    def test_rejects_date_only_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("2026-01-01", dt(2))

    def test_rejects_unparsable_string(self) -> None:
        with self.assertRaises(ValueError):
            Interval("not a timestamp", dt(2))

    def test_rejects_string_with_trailing_newline(self) -> None:
        with self.assertRaises(ValueError):
            Interval("2026-01-01T01:00:00+00:00\n", dt(2))

    def test_rejects_integer_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            Interval(1767229200, dt(2))  # type: ignore[arg-type]

    def test_rejects_none_endpoint(self) -> None:
        with self.assertRaises(TypeError):
            Interval(dt(1), None)  # type: ignore[arg-type]

    def test_rejects_bool_endpoint(self) -> None:
        with self.assertRaises(TypeError):
            Interval(True, dt(2))  # type: ignore[arg-type]

    def test_rejects_endpoint_outside_utc_range(self) -> None:
        west = timezone(timedelta(hours=-5))
        with self.assertRaises(ValueError):
            Interval(datetime(9999, 12, 31, 23, tzinfo=west), datetime(9999, 12, 31, 23, 30, tzinfo=west))

    def test_rejects_tzinfo_without_offset(self) -> None:
        class NoOffset(tzinfo):
            def utcoffset(self, _dt):  # type: ignore[override]
                return None

            def dst(self, _dt):  # type: ignore[override]
                return None

        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 1, tzinfo=NoOffset()), dt(2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_inputs_give_empty_list(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(()), [])
        self.assertEqual(merge_intervals(iter([])), [])

    def test_single_interval_is_returned(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2)])), [(1, 2)])

    def test_disjoint_intervals_are_sorted(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(5, 6), iv(1, 2)])), [(1, 2), (5, 6)])

    def test_overlapping_intervals_combine(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 4), iv(3, 6)])), [(1, 6)])

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 10), iv(3, 4)])), [(1, 10)])

    def test_touching_intervals_merge(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_one_second_gap_stays_separate(self) -> None:
        later = Interval(dt(2) + timedelta(seconds=1), dt(3))
        self.assertEqual(len(merge_intervals([iv(1, 2), later])), 2)

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_input_order_does_not_change_result(self) -> None:
        items = [iv(7, 8), iv(1, 3), iv(2, 4), iv(6, 7)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))
        self.assertEqual(spans(merge_intervals(items)), [(1, 4), (6, 8)])

    def test_accepts_pairs_of_datetimes_and_strings(self) -> None:
        result = merge_intervals(
            [
                (dt(1), dt(3)),
                ["2026-01-01T02:00:00Z", "2026-01-01T05:00:00Z"],
            ]
        )
        self.assertEqual(spans(result), [(1, 5)])

    def test_mixed_offsets_compare_by_instant(self) -> None:
        local = Interval(
            datetime(2026, 1, 1, 3, tzinfo=PLUS_TWO),
            datetime(2026, 1, 1, 4, tzinfo=PLUS_TWO),
        )
        self.assertEqual(spans(merge_intervals([local, iv(1, 2)])), [(1, 2)])

    def test_string_is_not_an_iterable_of_intervals(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("2026-01-01T01:00:00Z")

    def test_bytes_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(b"ab")

    def test_mapping_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals({"start": dt(1), "end": dt(2)})

    def test_non_iterable_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]

    def test_flat_pair_of_datetimes_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals((dt(1), dt(2)))  # type: ignore[arg-type]

    def test_item_of_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals([{"start": dt(1), "end": dt(2)}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals(["2026-01-01T01:00:00Z"])  # type: ignore[list-item]

    def test_pair_with_wrong_length_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(dt(1),)])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            merge_intervals([(dt(1), dt(2), dt(3))])  # type: ignore[list-item]

    def test_malformed_item_fails_whole_call(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([iv(1, 2), (dt(3), dt(3))])


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_side_gives_empty_result(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_overlap_is_returned(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 4)], [iv(3, 6)])), [(3, 4)])

    def test_touching_intervals_have_no_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_contained_interval_is_returned_whole(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 10)], [iv(3, 4)])), [(3, 4)])

    def test_multiple_pieces(self) -> None:
        result = intersect_intervals([iv(1, 5), iv(7, 10)], [iv(3, 8)])
        self.assertEqual(spans(result), [(3, 5), (7, 8)])

    def test_overlapping_inputs_are_merged_first(self) -> None:
        result = intersect_intervals([iv(1, 3), iv(2, 5)], [iv(4, 6)])
        self.assertEqual(spans(result), [(4, 5)])

    def test_is_symmetric(self) -> None:
        a = [iv(1, 5), iv(7, 10)]
        b = [iv(3, 8)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], "abc")


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_remove_keeps_base(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 4)], [])), [(1, 4)])

    def test_empty_base_gives_empty_result(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 4)]), [])

    def test_fully_covered_base_is_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), [])

    def test_middle_cut_splits_base(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 10)], [iv(3, 5)])), [(1, 3), (5, 10)])

    def test_cut_at_start_or_end_trims(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 10)], [iv(1, 3)])), [(3, 10)])
        self.assertEqual(spans(subtract_intervals([iv(1, 10)], [iv(8, 10)])), [(1, 8)])

    def test_touching_cut_changes_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3)], [iv(3, 5)])), [(1, 3)])
        self.assertEqual(spans(subtract_intervals([iv(3, 5)], [iv(1, 3)])), [(3, 5)])

    def test_cut_outside_base_changes_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2)], [iv(5, 6)])), [(1, 2)])

    def test_many_cuts_across_many_spans(self) -> None:
        base = [iv(0, 4), iv(6, 10), iv(12, 14)]
        remove = [iv(2, 7), iv(9, 13)]
        self.assertEqual(
            spans(subtract_intervals(base, remove)),
            [(0, 2), (7, 9), (13, 14)],
        )

    def test_remove_spanning_several_base_spans(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(0, 2), iv(3, 5)], [iv(1, 4)])),
            [(0, 1), (4, 5)],
        )

    def test_overlapping_remove_intervals_are_merged_first(self) -> None:
        self.assertEqual(
            spans(subtract_intervals([iv(0, 10)], [iv(1, 4), iv(3, 6)])),
            [(0, 1), (6, 10)],
        )

    def test_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_intervals(iv(1, 2), [])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_empty_input_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_single_interval_has_no_inner_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2)]), [])

    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(spans(find_gaps([iv(1, 2), iv(4, 5), iv(7, 8)])), [(2, 4), (5, 7)])

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), [])

    def test_overlapping_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(1, 5), iv(2, 3), iv(4, 8)]), [])

    def test_window_reports_leading_and_trailing_time(self) -> None:
        result = find_gaps([iv(3, 4)], window=iv(1, 6))
        self.assertEqual(spans(result), [(1, 3), (4, 6)])

    def test_window_with_no_intervals_is_one_gap(self) -> None:
        self.assertEqual(spans(find_gaps([], window=iv(1, 6))), [(1, 6)])

    def test_window_fully_covered_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(1, 6)), [])

    def test_window_as_pair(self) -> None:
        self.assertEqual(spans(find_gaps([iv(3, 4)], window=(dt(1), dt(6)))), [(1, 3), (4, 6)])

    def test_window_with_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], window="2026-01-01")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], window=42)  # type: ignore[arg-type]

    def test_window_that_is_empty_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([iv(1, 2)], window=(dt(3), dt(3)))

    def test_gap_boundaries_are_exact_to_the_microsecond(self) -> None:
        a = Interval(dt(1), dt(2))
        b = Interval(dt(2) + timedelta(microseconds=1), dt(3))
        (gap,) = find_gaps([a, b])
        self.assertEqual(gap.start, dt(2))
        self.assertEqual(gap.end, dt(2) + timedelta(microseconds=1))
        self.assertEqual(gap.duration, timedelta(microseconds=1))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(4, 7)]), timedelta(hours=4))

    def test_overlaps_are_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 4), iv(2, 6)]), timedelta(hours=5))

    def test_touching_intervals_add_up(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(2, 3)]), timedelta(hours=2))

    def test_duplicates_count_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 2), iv(1, 2)]), timedelta(hours=1))

    def test_microsecond_precision_is_exact(self) -> None:
        span = Interval(dt(0), dt(0) + timedelta(microseconds=1))
        self.assertEqual(total_duration([span]), timedelta(microseconds=1))

    def test_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            total_duration(None)  # type: ignore[arg-type]


class TestSetAlgebraInvariants(unittest.TestCase):
    def test_intersection_plus_difference_equals_base(self) -> None:
        base = [iv(0, 6), iv(8, 12)]
        other = [iv(4, 9), iv(11, 20)]
        inside = intersect_intervals(base, other)
        outside = subtract_intervals(base, other)
        self.assertEqual(total_duration(inside) + total_duration(outside), total_duration(base))

    def test_gaps_plus_coverage_fill_window(self) -> None:
        window = Interval(dt(0), dt(0) + timedelta(days=1))
        items = [iv(2, 5), iv(4, 9), iv(12, 13)]
        covered = total_duration(items)
        gaps = total_duration(find_gaps(items, window=window))
        self.assertEqual(covered + gaps, window.duration)

    def test_results_are_sorted_and_disjoint(self) -> None:
        result = merge_intervals([iv(9, 10), iv(1, 3), iv(2, 5), iv(5, 6)])
        for left, right in zip(result, result[1:]):
            self.assertLess(left.end, right.start)


if __name__ == "__main__":
    unittest.main()
