import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_079 import (
    GapReport,
    Interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    report_gaps,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc
H = timedelta(hours=1)
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def at(hours: int) -> datetime:
    return BASE + H * hours


def iv(a: int, b: int) -> Interval:
    return Interval(at(a), at(b))


class TestInterval(unittest.TestCase):
    def test_basic_fields_and_duration(self) -> None:
        i = iv(1, 4)
        self.assertEqual(i.start, at(1))
        self.assertEqual(i.end, at(4))
        self.assertEqual(i.duration, 3 * H)

    def test_is_frozen(self) -> None:
        i = iv(0, 1)
        with self.assertRaises(FrozenInstanceError):
            i.start = at(5)  # type: ignore[misc]

    def test_normalises_offsets_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        i = Interval(datetime(2026, 1, 1, 2, tzinfo=plus_two), at(1))
        self.assertEqual(i.start.utcoffset(), timedelta(0))
        self.assertEqual(i, iv(0, 1))

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaisesRegex(ValueError, "start < end"):
            Interval(at(2), at(2))

    def test_rejects_reversed_interval(self) -> None:
        with self.assertRaisesRegex(ValueError, "start < end"):
            Interval(at(3), at(2))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Interval(datetime(2026, 1, 1), at(1))
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Interval(at(0), datetime(2026, 1, 1, 5))

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaisesRegex(TypeError, "start must be a datetime"):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "end must be a datetime"):
            Interval(at(0), 1_700_000_000)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(None, at(1))  # type: ignore[arg-type]

    def test_rejects_bounds_that_overflow_utc(self) -> None:
        west = timezone(timedelta(hours=-5))
        with self.assertRaisesRegex(ValueError, "cannot be converted to UTC"):
            Interval(datetime.max.replace(tzinfo=west), datetime.max.replace(tzinfo=UTC))

    def test_ordering_and_equality(self) -> None:
        self.assertEqual(iv(0, 1), iv(0, 1))
        self.assertLess(iv(0, 1), iv(0, 2))
        self.assertLess(iv(0, 5), iv(1, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals(()), ())

    def test_single_interval(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2)]), (iv(1, 2),))

    def test_overlapping_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 3), iv(2, 5)]), (iv(0, 5),))

    def test_touching_half_open_intervals_merge(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 2), iv(2, 4)]), (iv(0, 4),))

    def test_gap_of_one_tick_is_kept(self) -> None:
        t = Interval(at(0), at(2))
        u = Interval(at(2) + timedelta(microseconds=1), at(4))
        self.assertEqual(merge_intervals([t, u]), (t, u))

    def test_contained_interval_is_absorbed(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(2, 3)]), (iv(0, 10),))

    def test_unsorted_input_sorted_output(self) -> None:
        result = merge_intervals([iv(8, 9), iv(0, 1), iv(4, 5)])
        self.assertEqual(result, (iv(0, 1), iv(4, 5), iv(8, 9)))

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), (iv(1, 2),))

    def test_deterministic_regardless_of_order(self) -> None:
        items = [iv(5, 7), iv(0, 2), iv(1, 3), iv(9, 9 + 1)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(i for i in [iv(0, 1), iv(1, 2)]), (iv(0, 2),))

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(None)  # type: ignore[arg-type]

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals(b"abc")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals(42)  # type: ignore[arg-type]

    def test_rejects_tuple_records(self) -> None:
        with self.assertRaisesRegex(TypeError, "Interval objects"):
            merge_intervals([(at(0), at(1))])  # type: ignore[list-item]

    def test_rejects_list_record_without_set_hashing(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([[at(0), at(1)]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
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

    def test_containment(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(2, 3)]), (iv(2, 3),))

    def test_multiple_pieces(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), (iv(2, 4), iv(6, 7), iv(9, 10)))

    def test_is_symmetric(self) -> None:
        a = [iv(0, 4), iv(6, 10)]
        b = [iv(2, 7)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [("a", "b")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            intersect_intervals(None, [iv(0, 1)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_no_removals(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 4)], []), (iv(0, 4),))

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 4)]), ())

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(0, 5)]), ())

    def test_middle_cut_splits(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(3, 5)]), (iv(0, 3), iv(5, 10))
        )

    def test_edge_trims(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(0, 2)]), (iv(2, 10),))
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(8, 10)]), (iv(0, 8),))

    def test_touching_removal_changes_nothing(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2)], [iv(2, 4)]), (iv(0, 2),))

    def test_multiple_cuts_and_base_pieces(self) -> None:
        base = [iv(0, 5), iv(7, 12)]
        removed = [iv(1, 2), iv(3, 4), iv(8, 9), iv(11, 20)]
        self.assertEqual(
            subtract_intervals(base, removed),
            (iv(0, 1), iv(2, 3), iv(4, 5), iv(7, 8), iv(9, 11)),
        )

    def test_removed_overlapping_each_other(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(2, 5), iv(4, 7)]),
            (iv(0, 2), iv(7, 10)),
        )

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], [{"start": at(0)}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            subtract_intervals(5, [iv(0, 1)])  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_empty_without_window(self) -> None:
        self.assertEqual(find_gaps([]), ())

    def test_single_interval_has_no_inner_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1)]), ())

    def test_gaps_between_stretches(self) -> None:
        self.assertEqual(
            find_gaps([iv(0, 1), iv(3, 4), iv(4, 5), iv(8, 9)]),
            (iv(1, 3), iv(5, 8)),
        )

    def test_touching_stretches_leave_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 1), iv(1, 2)]), ())

    def test_window_reports_leading_and_trailing(self) -> None:
        self.assertEqual(
            find_gaps([iv(2, 3)], window=iv(0, 6)),
            (iv(0, 2), iv(3, 6)),
        )

    def test_window_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10)], window=iv(2, 5)), ())

    def test_window_with_no_intervals_is_one_gap(self) -> None:
        self.assertEqual(find_gaps([], window=iv(1, 4)), (iv(1, 4),))

    def test_window_outside_intervals(self) -> None:
        self.assertEqual(find_gaps([iv(0, 2)], window=iv(5, 7)), (iv(5, 7),))

    def test_rejects_non_interval_window(self) -> None:
        with self.assertRaisesRegex(TypeError, "window"):
            find_gaps([iv(0, 1)], window=(at(0), at(1)))  # type: ignore[arg-type]

    def test_rejects_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1), "x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            find_gaps(None)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_sums_disjoint(self) -> None:
        self.assertEqual(total_duration([iv(0, 1), iv(5, 8)]), 4 * H)

    def test_overlap_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 4), iv(2, 6)]), 6 * H)

    def test_touching_counted_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 2), iv(2, 3)]), 3 * H)

    def test_microsecond_exactness(self) -> None:
        a = Interval(BASE, BASE + timedelta(microseconds=1))
        b = Interval(BASE + timedelta(microseconds=3), BASE + timedelta(microseconds=5))
        self.assertEqual(total_duration([a, b]), timedelta(microseconds=3))

    def test_rejects_bad_record(self) -> None:
        with self.assertRaises(TypeError):
            total_duration([3600])  # type: ignore[list-item]


class TestReportGaps(unittest.TestCase):
    def test_empty_without_window(self) -> None:
        self.assertEqual(
            report_gaps([]), GapReport(gaps=(), covered=timedelta(0), uncovered=timedelta(0))
        )

    def test_without_window(self) -> None:
        report = report_gaps([iv(0, 1), iv(3, 4)])
        self.assertEqual(report.gaps, (iv(1, 3),))
        self.assertEqual(report.covered, 2 * H)
        self.assertEqual(report.uncovered, 2 * H)

    def test_with_window_totals_equal_window(self) -> None:
        window = iv(0, 10)
        report = report_gaps([iv(-2, 2), iv(4, 5), iv(9, 20)], window=window)
        self.assertEqual(report.gaps, (iv(2, 4), iv(5, 9)))
        self.assertEqual(report.covered, 4 * H)
        self.assertEqual(report.uncovered, 6 * H)
        self.assertEqual(report.covered + report.uncovered, window.duration)

    def test_window_none_matches_find_gaps(self) -> None:
        items = [iv(0, 2), iv(5, 6)]
        self.assertEqual(report_gaps(items).gaps, find_gaps(items))

    def test_is_frozen(self) -> None:
        report = report_gaps([iv(0, 1)])
        with self.assertRaises(FrozenInstanceError):
            report.covered = timedelta(0)  # type: ignore[misc]

    def test_rejects_bad_window(self) -> None:
        with self.assertRaisesRegex(TypeError, "window"):
            report_gaps([iv(0, 1)], window="today")  # type: ignore[arg-type]

    def test_rejects_bad_intervals(self) -> None:
        with self.assertRaises(TypeError):
            report_gaps(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            report_gaps([None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
