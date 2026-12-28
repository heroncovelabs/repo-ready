import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_189 import (
    Interval,
    IntervalError,
    MergeReport,
    find_gaps,
    intersect_intervals,
    interval_from_record,
    merge_intervals,
    subtract_intervals,
    summarize,
    total_duration,
)

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(0, 90).duration, timedelta(minutes=90))

    def test_normalizes_zero_offset_to_utc(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        interval = Interval(datetime(2026, 1, 1, tzinfo=zero), datetime(2026, 1, 2, tzinfo=zero))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertIs(interval.end.tzinfo, timezone.utc)

    def test_microsecond_interval_is_valid(self) -> None:
        interval = Interval(BASE, BASE + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(BASE, BASE)
        with self.assertRaises(IntervalError):
            iv(10, 5)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(datetime(2026, 1, 1), at(1))

    def test_rejects_non_utc_offset(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(IntervalError):
            Interval(datetime(2026, 1, 1, tzinfo=plus_one), datetime(2026, 1, 2, tzinfo=plus_one))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            Interval("2026-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), 5)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        interval = iv(0, 1)
        with self.assertRaises(AttributeError):
            interval.start = at(5)  # type: ignore[misc]


class TestIntervalFromRecord(unittest.TestCase):
    def test_parses_iso_strings(self) -> None:
        interval = interval_from_record({"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00+00:00"})
        self.assertEqual(interval, iv(0, 60))

    def test_accepts_datetimes(self) -> None:
        self.assertEqual(interval_from_record({"start": at(0), "end": at(5)}), iv(0, 5))

    def test_rejects_malformed_records(self) -> None:
        bad_records = [
            ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
            {"start": "2026-01-01T00:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z", "label": "x"},
            {"start": "not-a-date", "end": "2026-01-01T01:00:00Z"},
            {"start": 0, "end": 60},
            {"start": None, "end": "2026-01-01T01:00:00Z"},
            {"start": "2026-01-01T00:00:00", "end": "2026-01-01T01:00:00"},
            {"start": "2026-01-01T00:00:00+02:00", "end": "2026-01-01T01:00:00+02:00"},
            {"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T00:00:00Z"},
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaises(IntervalError):
                    interval_from_record(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_overlapping_and_contained(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(5, 15), iv(6, 7)]), [iv(0, 15)])

    def test_touching_intervals_coalesce(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 10), iv(10, 20)]), [iv(0, 20)])

    def test_disjoint_preserved_and_sorted(self) -> None:
        self.assertEqual(merge_intervals([iv(30, 40), iv(0, 10), iv(15, 20)]), [iv(0, 10), iv(15, 20), iv(30, 40)])

    def test_order_independent(self) -> None:
        items = [iv(5, 8), iv(0, 3), iv(2, 6), iv(20, 25), iv(20, 21)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(reversed(items)), expected)
        self.assertEqual(merge_intervals(sorted(items, key=lambda i: i.end)), expected)
        self.assertEqual(expected, [iv(0, 8), iv(20, 25)])

    def test_duplicates(self) -> None:
        self.assertEqual(merge_intervals([iv(0, 5), iv(0, 5)]), [iv(0, 5)])

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(n, n + 1) for n in range(3)), [iv(0, 3)])

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(0, 1), (at(2), at(3))])  # type: ignore[list-item]

    def test_rejects_string_and_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals({"start": at(0), "end": at(1)})  # type: ignore[arg-type]


class TestFindGaps(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(find_gaps([]), [])

    def test_interior_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(20, 30), iv(0, 10), iv(5, 12)]), [iv(12, 20)])

    def test_touching_has_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(0, 10), iv(10, 20)]), [])

    def test_within_window_reports_edges(self) -> None:
        self.assertEqual(
            find_gaps([iv(10, 20), iv(30, 40)], within=iv(0, 50)),
            [iv(0, 10), iv(20, 30), iv(40, 50)],
        )

    def test_within_window_clips_outside_coverage(self) -> None:
        self.assertEqual(find_gaps([iv(-10, 5), iv(45, 60)], within=iv(0, 50)), [iv(5, 45)])

    def test_within_empty_input_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], within=iv(0, 50)), [iv(0, 50)])

    def test_within_fully_covered(self) -> None:
        self.assertEqual(find_gaps([iv(-1, 51)], within=iv(0, 50)), [])

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(0, 1)], within=(at(0), at(1)))  # type: ignore[arg-type]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), [])
        self.assertEqual(intersect_intervals([iv(0, 10)], []), [])
        self.assertEqual(intersect_intervals([], [iv(0, 10)]), [])

    def test_overlaps(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 10), iv(20, 30)], [iv(5, 25)]),
            [iv(5, 10), iv(20, 25)],
        )

    def test_touching_is_disjoint(self) -> None:
        self.assertEqual(intersect_intervals([iv(0, 10)], [iv(10, 20)]), [])

    def test_unmerged_inputs(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(5, 15), iv(0, 10)], [iv(8, 9), iv(12, 30), iv(9, 12)]),
            [iv(8, 15)],
        )

    def test_commutative(self) -> None:
        left = [iv(0, 4), iv(6, 12), iv(15, 18)]
        right = [iv(3, 7), iv(11, 16)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))
        self.assertEqual(intersect_intervals(left, right), [iv(3, 4), iv(6, 7), iv(11, 12), iv(15, 16)])

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(0, 1)], [None])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(0, 10)]), [])
        self.assertEqual(subtract_intervals([iv(5, 10)], []), [iv(5, 10)])

    def test_punch_hole(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(3, 6)]), [iv(0, 3), iv(6, 10)])

    def test_trim_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(-5, 2), iv(8, 15)]), [iv(2, 8)])

    def test_touching_removal_has_no_effect(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10)], [iv(10, 20), iv(-5, 0)]), [iv(0, 10)])

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 10), iv(20, 30)], [iv(0, 30)]), [])

    def test_multiple_bases_and_cuts(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(20, 30), iv(0, 10)], [iv(25, 26), iv(5, 22)]),
            [iv(0, 5), iv(22, 25), iv(26, 30)],
        )

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(0, 1)], ["x"])  # type: ignore[list-item]


class TestTotals(unittest.TestCase):
    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(0, 10), iv(5, 15), iv(20, 21)]), timedelta(minutes=16))

    def test_total_duration_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_total_duration_is_exact(self) -> None:
        tiny = [Interval(BASE + timedelta(microseconds=2 * n), BASE + timedelta(microseconds=2 * n + 1)) for n in range(1000)]
        self.assertEqual(total_duration(tiny), timedelta(microseconds=1000))

    def test_summarize(self) -> None:
        report = summarize([iv(30, 40), iv(0, 10), iv(5, 12)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(0, 12), iv(30, 40)),
                gaps=(iv(12, 30),),
                total_duration=timedelta(minutes=22),
                gap_duration=timedelta(minutes=18),
            ),
        )

    def test_summarize_empty(self) -> None:
        self.assertEqual(summarize([]), MergeReport((), (), timedelta(0), timedelta(0)))


if __name__ == "__main__":
    unittest.main()
