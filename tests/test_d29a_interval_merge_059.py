import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_059 import (
    Interval,
    MergeReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    merge_report,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(a: int, b: int) -> Interval:
    return Interval(ts(a), ts(b))


class TestInterval(unittest.TestCase):
    def test_valid_interval_exposes_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_aware_non_utc_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        item = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_two), ts(3))
        self.assertEqual(item.start, ts(0))
        self.assertEqual(item.start.utcoffset(), timedelta(0))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]

    def test_rejects_non_datetime_start(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", ts(1))  # type: ignore[arg-type]

    def test_rejects_date_instead_of_datetime(self) -> None:
        from datetime import date

        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), ts(1))  # type: ignore[arg-type]

    def test_rejects_non_datetime_end(self) -> None:
        with self.assertRaises(TypeError):
            Interval(ts(0), 1.5)  # type: ignore[arg-type]

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1, 0), ts(1))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(1), ts(1))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaises(ValueError):
            Interval(ts(2), ts(1))

    def test_rejects_utc_overflow_after_conversion(self) -> None:
        far = timezone(timedelta(hours=5))
        with self.assertRaises(ValueError):
            Interval(datetime.min.replace(tzinfo=far), ts(1))

    def test_ordering_is_by_start_then_end(self) -> None:
        self.assertLess(iv(1, 2), iv(1, 3))
        self.assertLess(iv(1, 5), iv(2, 3))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_generator_input_is_accepted(self) -> None:
        self.assertEqual(merge_intervals(x for x in [iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 3), iv(2, 5)]), (iv(1, 5),))

    def test_touching_half_open_intervals_are_joined(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(2, 3)]), (iv(1, 3),))

    def test_gap_of_one_microsecond_is_kept(self) -> None:
        a = Interval(ts(1), ts(2))
        b = Interval(ts(2) + timedelta(microseconds=1), ts(3))
        self.assertEqual(merge_intervals([a, b]), (a, b))

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3)]), (iv(1, 10),))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        result = merge_intervals([iv(5, 6), iv(1, 2), iv(3, 4)])
        self.assertEqual(result, (iv(1, 2), iv(3, 4), iv(5, 6)))

    def test_order_independent_result(self) -> None:
        items = [iv(1, 4), iv(3, 6), iv(8, 9), iv(9, 10)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(5)  # type: ignore[arg-type]

    def test_rejects_single_interval_not_wrapped_in_list(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(iv(1, 2))

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("ab")  # type: ignore[arg-type]

    def test_rejects_tuple_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(ts(1), ts(2))])  # type: ignore[list-item]

    def test_rejects_list_record_without_crashing_on_hash(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[ts(1), ts(2)]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]

    def test_error_names_bad_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"intervals\[1\]"):
            merge_intervals([iv(1, 2), "x"])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_overlap_is_returned(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 4)], [iv(3, 6)]), (iv(3, 4),))

    def test_touching_intervals_have_no_intersection(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_empty_either_side_gives_empty(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_multiple_pieces(self) -> None:
        first = [iv(0, 3), iv(5, 9)]
        second = [iv(2, 6), iv(8, 12)]
        self.assertEqual(
            intersect_intervals(first, second), (iv(2, 3), iv(5, 6), iv(8, 9))
        )

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 2), iv(1, 4)], [iv(3, 5)]), (iv(3, 4),)
        )

    def test_is_symmetric(self) -> None:
        a = [iv(0, 5), iv(7, 8)]
        b = [iv(4, 9)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_first_argument(self) -> None:
        with self.assertRaisesRegex(TypeError, "first"):
            intersect_intervals([("a", "b")], [iv(1, 2)])  # type: ignore[list-item]

    def test_rejects_bad_second_argument(self) -> None:
        with self.assertRaisesRegex(TypeError, "second"):
            intersect_intervals([iv(1, 2)], 7)  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_splits_interval(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_no_overlap_keeps_original(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(5, 6)]), (iv(0, 2),))

    def test_touching_removal_keeps_original(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 10)]), ())

    def test_removal_at_start_and_end(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 1), iv(9, 10)]), (iv(1, 9),))

    def test_subtracting_empty_keeps_merged_first(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(1, 3)], []), (iv(0, 3),))

    def test_subtracting_from_empty_gives_empty(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 3)]), ())

    def test_several_holes(self) -> None:
        result = subtract_intervals([iv(0, 20)], [iv(2, 4), iv(6, 8), iv(15, 16)])
        self.assertEqual(result, (iv(0, 2), iv(4, 6), iv(8, 15), iv(16, 20)))

    def test_is_not_symmetric(self) -> None:
        self.assertNotEqual(
            subtract_intervals([iv(0, 5)], [iv(3, 8)]),
            subtract_intervals([iv(3, 8)], [iv(0, 5)]),
        )

    def test_rejects_bad_second_argument(self) -> None:
        with self.assertRaisesRegex(TypeError, "second"):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_inner_gaps_without_window(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(4, 5), iv(7, 8)]), (iv(2, 4), iv(5, 7)))

    def test_single_interval_has_no_inner_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2)]), ())

    def test_empty_without_window_gives_empty(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_empty_with_window_gives_whole_window(self) -> None:
        self.assertEqual(find_gaps([], iv(1, 5)), (iv(1, 5),))

    def test_window_gaps_include_edges(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3), iv(5, 6)], iv(0, 8)),
            (iv(0, 2), iv(3, 5), iv(6, 8)),
        )

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], iv(2, 5)), ())

    def test_intervals_outside_window_do_not_create_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)], iv(5, 6)), (iv(5, 6),))

    def test_touching_intervals_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2), iv(2, 4)]), ())

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], (ts(0), ts(1)))  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 3), iv(2, 5)]), timedelta(hours=5))

    def test_disjoint_intervals_add_up(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(2, 4)]), timedelta(hours=3))

    def test_microsecond_precision_is_exact(self) -> None:
        a = Interval(ts(0), ts(0) + timedelta(microseconds=1))
        self.assertEqual(total_duration([a]), timedelta(microseconds=1))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([iv(0, 1), 3])  # type: ignore[list-item]


class TestMergeReport(unittest.TestCase):
    def test_report_without_window(self) -> None:
        report = merge_report([iv(0, 2), iv(1, 3), iv(5, 6)])
        self.assertIsInstance(report, MergeReport)
        self.assertEqual(report.merged, (iv(0, 3), iv(5, 6)))
        self.assertEqual(report.gaps, (iv(3, 5),))
        self.assertEqual(report.total, timedelta(hours=4))

    def test_report_with_window_clips_and_reports_gaps(self) -> None:
        report = merge_report([iv(0, 3), iv(5, 9)], iv(2, 7))
        self.assertEqual(report.merged, (iv(2, 3), iv(5, 7)))
        self.assertEqual(report.gaps, (iv(3, 5),))
        self.assertEqual(report.total, timedelta(hours=3))

    def test_empty_report(self) -> None:
        report = merge_report([])
        self.assertEqual(report, MergeReport(merged=(), gaps=(), total=timedelta(0)))

    def test_empty_with_window_is_all_gap(self) -> None:
        report = merge_report([], iv(0, 4))
        self.assertEqual(report.merged, ())
        self.assertEqual(report.gaps, (iv(0, 4),))
        self.assertEqual(report.total, timedelta(0))

    def test_report_is_deterministic(self) -> None:
        items = [iv(4, 5), iv(0, 1), iv(0, 2)]
        self.assertEqual(merge_report(items), merge_report(list(reversed(items))))

    def test_rejects_bad_window_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "window"):
            merge_report([iv(0, 1)], "window")  # type: ignore[arg-type]

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            merge_report([{"start": ts(0), "end": ts(1)}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
