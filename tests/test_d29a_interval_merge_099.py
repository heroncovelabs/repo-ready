import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_099 import (
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_utc_timestamp,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


def spans(items) -> list[tuple[int, int]]:
    return [(i.start.hour, i.end.hour) for i in items]


class TestInterval(unittest.TestCase):
    def test_happy_path_keeps_bounds(self) -> None:
        item = iv(1, 2)
        self.assertEqual(item.start, ts(1))
        self.assertEqual(item.end, ts(2))
        self.assertEqual(item.duration, timedelta(hours=1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]

    def test_iso_strings_are_accepted_and_normalised_to_utc(self) -> None:
        item = Interval("2026-01-01T01:00:00+02:00", "2026-01-01T03:00:00Z")
        self.assertEqual(item.start, datetime(2025, 12, 31, 23, tzinfo=UTC))
        self.assertEqual(item.end, ts(3))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_aware_datetime_with_offset_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 5, tzinfo=plus_two), ts(4))
        self.assertEqual(item.start, ts(3))
        self.assertIs(item.start.tzinfo, UTC)

    def test_start_equal_to_end_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "before end"):
            Interval(ts(1), ts(1))

    def test_start_after_end_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "before end"):
            Interval(ts(2), ts(1))

    def test_naive_datetime_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Interval(datetime(2026, 1, 1, 1), ts(2))

    def test_wrong_type_bound_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Interval(1767225600, ts(2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(None, ts(2))  # type: ignore[arg-type]

    def test_bad_iso_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ISO-8601"):
            Interval("not a time", ts(2))

    def test_out_of_range_timestamp_is_rejected(self) -> None:
        far = datetime.min.replace(tzinfo=timezone(timedelta(hours=5)))
        with self.assertRaisesRegex(ValueError, "out of range"):
            parse_utc_timestamp(far)

    def test_overlaps_is_half_open(self) -> None:
        self.assertTrue(iv(1, 3).overlaps(iv(2, 4)))
        self.assertFalse(iv(1, 2).overlaps(iv(2, 3)))  # touching only


class TestParseUtcTimestamp(unittest.TestCase):
    def test_returns_utc_datetime(self) -> None:
        parsed = parse_utc_timestamp("2026-06-01T12:00:00+00:00")
        self.assertEqual(parsed, datetime(2026, 6, 1, 12, tzinfo=UTC))

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            parse_utc_timestamp(True)

    def test_rejects_non_string_bytes(self) -> None:
        with self.assertRaises(TypeError):
            parse_utc_timestamp(b"2026-01-01T00:00:00Z")


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_single_interval_is_returned(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_intervals_are_combined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 3), iv(2, 5)])), [(1, 5)])

    def test_touching_intervals_are_combined(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(2, 3)])), [(1, 3)])

    def test_contained_interval_does_not_shrink_result(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 6), iv(2, 3)])), [(1, 6)])

    def test_disjoint_intervals_stay_separate_and_sorted(self) -> None:
        result = merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])
        self.assertEqual(spans(result), [(1, 2), (3, 4), (5, 6)])

    def test_output_is_independent_of_input_order(self) -> None:
        items = [iv(1, 3), iv(2, 4), iv(6, 7), iv(7, 8), iv(0, 1)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_accepts_pairs_and_mixed_records(self) -> None:
        result = merge_intervals([(ts(1), ts(2)), [ts(2), ts(3)], iv(5, 6)])
        self.assertEqual(spans(result), [(1, 3), (5, 6)])

    def test_accepts_generator(self) -> None:
        result = merge_intervals(iv(i, i + 1) for i in range(3))
        self.assertEqual(spans(result), [(0, 3)])

    def test_iso_string_pairs_are_accepted(self) -> None:
        result = merge_intervals(
            [("2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z")]
        )
        self.assertEqual(spans(result), [(0, 2)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(1, 2), iv(1, 2)])), [(1, 2)])

    def test_rejects_string_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")

    def test_rejects_mapping_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals({"start": ts(1), "end": ts(2)})

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_none_collection(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_malformed_record_type(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), "2026-01-01"])

    def test_rejects_nested_list_as_bound(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[[ts(1), ts(2)], ts(3)]])

    def test_rejects_record_with_wrong_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "2 items"):
            merge_intervals([(ts(1),)])
        with self.assertRaisesRegex(ValueError, "2 items"):
            merge_intervals([(ts(1), ts(2), ts(3))])

    def test_rejects_empty_pair_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "2 items"):
            merge_intervals([()])

    def test_rejects_record_with_reversed_bounds(self) -> None:
        with self.assertRaisesRegex(ValueError, "before end"):
            merge_intervals([(ts(3), ts(1))])

    def test_rejects_record_with_non_datetime_bound(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(ts(1), 2)])

    def test_rejects_record_with_naive_bound(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(datetime(2026, 1, 1), ts(2))])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap_is_returned(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(1, 4)], [iv(2, 6)])), [(2, 4)])

    def test_touching_intervals_have_no_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_empty_either_side_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_multiple_pieces(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 10)]
        self.assertEqual(spans(intersect_intervals(first, second)), [(2, 3), (5, 6), (8, 9)])

    def test_is_symmetric(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 10)]
        self.assertEqual(
            intersect_intervals(first, second), intersect_intervals(second, first)
        )

    def test_inputs_with_overlaps_are_merged_first(self) -> None:
        self.assertEqual(spans(intersect_intervals([iv(0, 2), iv(1, 4)], [iv(3, 5)])), [(3, 4)])

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [None])

    def test_rejects_non_iterable_second_argument(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], 3)  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_removals_returns_merged_base(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 3), iv(2, 5)], [])), [(1, 5)])

    def test_removal_from_middle_splits(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 10)], [iv(3, 5)])), [(0, 3), (5, 10)])

    def test_removal_covering_base_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(0, 10)]), ())

    def test_touching_removal_changes_nothing(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(1, 2)], [iv(2, 3)])), [(1, 2)])

    def test_removal_at_edges_trims(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(0, 5)], [iv(0, 1), iv(4, 5)])), [(1, 4)])

    def test_multiple_removals_on_one_base(self) -> None:
        result = subtract_intervals([iv(0, 10)], [iv(1, 2), iv(4, 6), iv(8, 9)])
        self.assertEqual(spans(result), [(0, 1), (2, 4), (6, 8), (9, 10)])

    def test_removal_overlapping_outside_of_base(self) -> None:
        self.assertEqual(spans(subtract_intervals([iv(2, 4)], [iv(0, 3)])), [(3, 4)])

    def test_empty_base_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())

    def test_result_is_disjoint_and_sorted(self) -> None:
        result = subtract_intervals([iv(0, 4), iv(6, 9)], [iv(1, 2), iv(3, 7)])
        self.assertEqual(spans(result), [(0, 1), (2, 3), (7, 9)])

    def test_rejects_malformed_removal(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [42])

    def test_rejects_wrong_container_for_base(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals(b"ab", [iv(0, 1)])


class TestFindGaps(unittest.TestCase):
    def test_reports_uncovered_parts_of_window(self) -> None:
        gaps = find_gaps([iv(2, 3), iv(5, 6)], iv(0, 8))
        self.assertEqual(spans(gaps), [(0, 2), (3, 5), (6, 8)])

    def test_full_coverage_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 8)], iv(1, 7)), ())

    def test_no_intervals_is_one_gap_equal_to_window(self) -> None:
        self.assertEqual(find_gaps([], iv(1, 4)), (iv(1, 4),))

    def test_intervals_outside_window_do_not_create_gaps(self) -> None:
        self.assertEqual(spans(find_gaps([iv(0, 1), iv(9, 10)], iv(2, 4))), [(2, 4)])

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)], iv(0, 4)), ())

    def test_window_may_be_pair(self) -> None:
        gaps = find_gaps([iv(1, 2)], (ts(0), ts(3)))
        self.assertEqual(spans(gaps), [(0, 1), (2, 3)])

    def test_rejects_invalid_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "before end"):
            find_gaps([], (ts(3), ts(1)))
        with self.assertRaises(TypeError):
            find_gaps([], 5)  # type: ignore[arg-type]

    def test_rejects_malformed_interval_record(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([None], iv(0, 1))


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint_intervals(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(3, 5)]), timedelta(hours=3))

    def test_overlaps_are_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_touching_counts_fully(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(1, 2)]), timedelta(hours=2))

    def test_duration_plus_gaps_equals_window(self) -> None:
        items = [iv(1, 3), iv(4, 5)]
        window = iv(0, 6)
        covered = total_duration(items)
        gaps = total_duration(find_gaps(items, window))
        self.assertEqual(covered + gaps, window.duration)

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([3.5])


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_return_identical_results(self) -> None:
        items = [iv(5, 7), iv(0, 2), iv(1, 3)]
        self.assertEqual(merge_intervals(items), merge_intervals(items))
        self.assertEqual(
            subtract_intervals(items, [iv(1, 6)]),
            subtract_intervals(items, [iv(1, 6)]),
        )

    def test_results_are_tuples_of_intervals(self) -> None:
        for result in (
            merge_intervals([iv(0, 1)]),
            intersect_intervals([iv(0, 2)], [iv(1, 3)]),
            subtract_intervals([iv(0, 2)], [iv(1, 3)]),
            find_gaps([iv(0, 1)], iv(0, 3)),
        ):
            self.assertIsInstance(result, tuple)
            self.assertTrue(all(isinstance(item, Interval) for item in result))


if __name__ == "__main__":
    unittest.main()
