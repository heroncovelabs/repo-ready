import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_019 import (
    Interval,
    IntervalReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    subtract_intervals,
    summarize_intervals,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 19, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = Interval(at(1), at(2, 30))
        self.assertEqual(interval.duration, timedelta(hours=1, minutes=30))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(0)  # type: ignore[misc]

    def test_zero_offset_timezone_is_normalized_to_utc(self) -> None:
        zero = timezone(timedelta(0), "Z")
        interval = Interval(datetime(2026, 1, 1, tzinfo=zero), datetime(2026, 1, 2, tzinfo=zero))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        expected = Interval(
            datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 2, tzinfo=timezone.utc)
        )
        self.assertEqual(interval, expected)

    def test_smallest_interval_is_one_microsecond(self) -> None:
        interval = Interval(at(1), at(1) + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_inverted(self) -> None:
        with self.assertRaises(ValueError):
            Interval(at(1), at(1))
        with self.assertRaises(ValueError):
            Interval(at(2), at(1))

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 1, 1), at(1))
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(ValueError):
            Interval(at(1), datetime(2026, 12, 19, 5, tzinfo=plus_one))

    def test_rejects_non_datetime_bounds(self) -> None:
        with self.assertRaises(TypeError):
            Interval(date(2026, 1, 1), at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(1), "2026-12-19T02:00:00Z")  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_parses_iso_strings_with_z_and_offset(self) -> None:
        interval = parse_interval(
            {"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00+00:00"}
        )
        self.assertEqual(interval, iv(1, 2))

    def test_accepts_datetimes(self) -> None:
        self.assertEqual(parse_interval({"start": at(1), "end": at(2)}), iv(1, 2))

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            parse_interval(["2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "missing end"):
            parse_interval({"start": "2026-12-19T01:00:00Z"})
        with self.assertRaisesRegex(ValueError, "not a valid ISO datetime"):
            parse_interval({"start": "yesterday", "end": "2026-12-19T02:00:00Z"})
        with self.assertRaises(ValueError):
            parse_interval({"start": "2026-12-19T01:00:00", "end": "2026-12-19T02:00:00Z"})
        with self.assertRaises(ValueError):
            parse_interval({"start": "2026-12-19T01:00:00+02:00", "end": "2026-12-19T02:00:00Z"})
        with self.assertRaises(TypeError):
            parse_interval({"start": 1700000000, "end": "2026-12-19T02:00:00Z"})
        with self.assertRaises(ValueError):
            parse_interval({"start": "2026-12-19T02:00:00Z", "end": "2026-12-19T01:00:00Z"})


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(total_duration([]), timedelta(0))

    def test_merges_overlapping_touching_and_contained(self) -> None:
        intervals = [iv(8, 9), iv(1, 3), iv(2, 4), iv(4, 5), iv(10, 12), iv(10, 11)]
        self.assertEqual(merge_intervals(intervals), [iv(1, 5), iv(8, 9), iv(10, 12)])

    def test_order_independent_and_accepts_generators(self) -> None:
        intervals = [iv(5, 6), iv(1, 2), iv(3, 4), iv(1, 2)]
        expected = [iv(1, 2), iv(3, 4), iv(5, 6)]
        self.assertEqual(merge_intervals(intervals), expected)
        self.assertEqual(merge_intervals(reversed(intervals)), expected)
        self.assertEqual(merge_intervals(x for x in intervals), expected)

    def test_microsecond_gap_is_kept(self) -> None:
        tiny = timedelta(microseconds=1)
        left = Interval(at(1), at(2))
        right = Interval(at(2) + tiny, at(3))
        self.assertEqual(merge_intervals([right, left]), [left, right])
        self.assertEqual(find_gaps([left, right]), [Interval(at(2), at(2) + tiny)])

    def test_gaps_and_total_duration(self) -> None:
        intervals = [iv(1, 3), iv(2, 4), iv(6, 7), iv(9, 10)]
        self.assertEqual(find_gaps(intervals), [iv(4, 6), iv(7, 9)])
        self.assertEqual(total_duration(intervals), timedelta(hours=5))

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), (at(3), at(4))])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_intervals({"start": at(1), "end": at(2)})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("2026")  # type: ignore[arg-type]


class TestIntersectIntervals(unittest.TestCase):
    def test_intersection(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(11, 14), iv(0, 1)]
        self.assertEqual(intersect_intervals(left, right), [iv(3, 5), iv(8, 9), iv(11, 12)])
        self.assertEqual(intersect_intervals(right, left), [iv(3, 5), iv(8, 9), iv(11, 12)])

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_subtracts_middle_edges_and_spanning_cuts(self) -> None:
        base = [iv(1, 10), iv(12, 14), iv(16, 18)]
        removed = [iv(3, 4), iv(0, 2), iv(9, 13), iv(16, 18)]
        self.assertEqual(subtract_intervals(base, removed), [iv(2, 3), iv(4, 9), iv(13, 14)])

    def test_touching_cut_leaves_base_intact(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), [iv(2, 4)])

    def test_cut_covering_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4), iv(5, 6)], [iv(1, 7)]), [])

    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(2, 3), iv(1, 2)], []), [iv(1, 3)])

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], ["2026-12-19"])  # type: ignore[list-item]


class TestSummarizeIntervals(unittest.TestCase):
    def test_report(self) -> None:
        report = summarize_intervals([iv(6, 7), iv(1, 3), iv(2, 4), iv(9, 10)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(1, 4), iv(6, 7), iv(9, 10)),
                gaps=(iv(4, 6), iv(7, 9)),
                covered=timedelta(hours=5),
                gap_total=timedelta(hours=4),
            ),
        )

    def test_empty_report(self) -> None:
        self.assertEqual(
            summarize_intervals([]),
            IntervalReport(merged=(), gaps=(), covered=timedelta(0), gap_total=timedelta(0)),
        )

    def test_single_interval_has_no_gaps(self) -> None:
        report = summarize_intervals([iv(1, 2)])
        self.assertEqual(report.gaps, ())
        self.assertEqual(report.covered, timedelta(hours=1))


if __name__ == "__main__":
    unittest.main()
