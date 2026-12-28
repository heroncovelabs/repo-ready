import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_139 import (
    Interval,
    IntervalReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_intervals,
    subtract_intervals,
    summarize_intervals,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 19, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_order(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))
        self.assertLess(iv(1, 3), iv(1, 4))
        self.assertLess(iv(1, 4), iv(2, 3))

    def test_normalizes_equivalent_utc_tzinfo(self) -> None:
        zero = timezone(timedelta(0), "Zulu")
        interval = Interval(at(1).replace(tzinfo=zero), at(2).replace(tzinfo=zero))
        self.assertIs(interval.start.tzinfo, UTC)
        self.assertEqual(interval, iv(1, 2))

    def test_rejects_empty_and_reversed(self) -> None:
        for start, end in ((at(1), at(1)), (at(2), at(1))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_rejects_naive_and_non_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        for start in (datetime(2026, 12, 19, 1), at(1).replace(tzinfo=plus_two)):
            with self.subTest(start=start), self.assertRaises(ValueError):
                Interval(start, at(5))

    def test_rejects_non_datetime(self) -> None:
        for bad in ("2026-12-19T01:00:00Z", 0, None, at(1).date()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Interval(bad, at(5))  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).end = at(3)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_parses_iso_strings_and_datetimes(self) -> None:
        self.assertEqual(
            parse_interval({"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00+00:00"}),
            iv(1, 2),
        )
        self.assertEqual(parse_interval({"start": at(1), "end": "2026-12-19T02:00Z"}), iv(1, 2))

    def test_parse_intervals_keeps_input_order(self) -> None:
        records = [
            {"start": "2026-12-19T03:00:00Z", "end": "2026-12-19T04:00:00Z"},
            {"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00Z"},
        ]
        self.assertEqual(parse_intervals(records), [iv(3, 4), iv(1, 2)])
        self.assertEqual(parse_intervals([]), [])

    def test_malformed_records_raise(self) -> None:
        for record in (
            ["2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z"],
            {"start": "2026-12-19T01:00:00Z"},
            {"end": "2026-12-19T02:00:00Z"},
            {"start": "yesterday", "end": "2026-12-19T02:00:00Z"},
            {"start": "2026-12-19T25:00:00Z", "end": "2026-12-19T02:00:00Z"},
            {"start": 1766106000, "end": "2026-12-19T02:00:00Z"},
            {"start": None, "end": "2026-12-19T02:00:00Z"},
            {"start": "2026-12-19T01:00:00", "end": "2026-12-19T02:00:00"},
            {"start": "2026-12-19T01:00:00+01:00", "end": "2026-12-19T02:00:00Z"},
            {"start": "2026-12-19T02:00:00Z", "end": "2026-12-19T02:00:00Z"},
            {"start": "2026-12-19T03:00:00Z", "end": "2026-12-19T02:00:00Z"},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_touching_and_contained(self) -> None:
        intervals = [iv(5, 7), iv(1, 3), iv(2, 4), iv(4, 5), iv(9, 12), iv(10, 11)]
        self.assertEqual(merge_intervals(intervals), [iv(1, 7), iv(9, 12)])

    def test_keeps_disjoint_sorted(self) -> None:
        self.assertEqual(merge_intervals([iv(6, 7), iv(1, 2), iv(3, 4)]), [iv(1, 2), iv(3, 4), iv(6, 7)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 2), iv(1, 2)]), [iv(1, 2)])

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(iv(h, h + 1) for h in (3, 1)), [iv(1, 2), iv(3, 4)])

    def test_order_independent(self) -> None:
        intervals = [iv(8, 9), iv(1, 4), iv(3, 6), iv(10, 12), iv(6, 7)]
        self.assertEqual(merge_intervals(intervals), merge_intervals(reversed(intervals)))

    def test_one_microsecond_gap_is_kept(self) -> None:
        tick = timedelta(microseconds=1)
        first = Interval(at(1), at(2))
        second = Interval(at(2) + tick, at(3))
        self.assertEqual(merge_intervals([second, first]), [first, second])
        self.assertEqual(find_gaps([first, second]), [Interval(at(2), at(2) + tick)])

    def test_rejects_non_interval_items(self) -> None:
        for bad in ((at(1), at(2)), {"start": at(1), "end": at(2)}, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_intervals([iv(1, 2), bad])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_intersects_multiple_pieces(self) -> None:
        first = [iv(1, 5), iv(8, 12)]
        second = [iv(0, 2), iv(4, 9), iv(11, 14)]
        self.assertEqual(intersect_intervals(first, second), [iv(1, 2), iv(4, 5), iv(8, 9), iv(11, 12)])

    def test_is_symmetric(self) -> None:
        first = [iv(1, 5), iv(8, 12)]
        second = [iv(0, 2), iv(4, 9)]
        self.assertEqual(intersect_intervals(first, second), intersect_intervals(second, first))

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 3), iv(2, 6)], [iv(4, 8)]), [iv(4, 6)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            intersect_intervals([iv(1, 2)], ["bad"])  # type: ignore[list-item]


class TestSubtractIntervals(unittest.TestCase):
    def test_punches_holes(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10)], [iv(2, 3), iv(5, 6), iv(9, 12)]),
            [iv(1, 2), iv(3, 5), iv(6, 9)],
        )

    def test_removal_spanning_several_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 3), iv(4, 6), iv(7, 9)], [iv(2, 8)]),
            [iv(1, 2), iv(8, 9)],
        )

    def test_touching_removals_leave_interval_intact(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), [iv(2, 4)])

    def test_full_cover_removes_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4), iv(5, 6)], [iv(1, 7)]), [])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(2, 4)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(2, 3), iv(1, 2)], []), [iv(1, 3)])

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


class TestGapsAndDurations(unittest.TestCase):
    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(find_gaps([iv(6, 8), iv(1, 2), iv(2, 3), iv(4, 5)]), [iv(3, 4), iv(5, 6)])

    def test_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(1, 2)]), [])
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), [])

    def test_gaps_within_window(self) -> None:
        self.assertEqual(find_gaps([iv(2, 3), iv(5, 12)], window=iv(1, 8)), [iv(1, 2), iv(3, 5)])
        self.assertEqual(find_gaps([], window=iv(1, 8)), [iv(1, 8)])

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([iv(1, 2)], window=(at(0), at(3)))  # type: ignore[arg-type]

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 4), iv(2, 5), iv(7, 8)]), timedelta(hours=5))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_total_duration_is_exact(self) -> None:
        tick = timedelta(microseconds=1)
        self.assertEqual(total_duration([Interval(at(1), at(1) + tick)] * 3), tick)

    def test_spans_across_days(self) -> None:
        late = Interval(datetime(2026, 12, 31, 23, tzinfo=UTC), datetime(2027, 1, 1, 1, tzinfo=UTC))
        self.assertEqual(total_duration([late]), timedelta(hours=2))


class TestSummarizeIntervals(unittest.TestCase):
    def test_summary_without_window(self) -> None:
        report = summarize_intervals([iv(4, 6), iv(1, 3), iv(2, 4), iv(8, 9)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=[iv(1, 6), iv(8, 9)],
                gaps=[iv(6, 8)],
                covered=timedelta(hours=6),
                uncovered=timedelta(hours=2),
            ),
        )

    def test_summary_clips_to_window(self) -> None:
        window = iv(2, 10)
        report = summarize_intervals([iv(0, 3), iv(5, 6), iv(9, 12)], window=window)
        self.assertEqual(report.merged, [iv(2, 3), iv(5, 6), iv(9, 10)])
        self.assertEqual(report.gaps, [iv(3, 5), iv(6, 9)])
        self.assertEqual(report.covered, timedelta(hours=3))
        self.assertEqual(report.uncovered, timedelta(hours=5))
        self.assertEqual(report.covered + report.uncovered, window.duration)

    def test_empty_summary(self) -> None:
        self.assertEqual(summarize_intervals([]), IntervalReport([], [], timedelta(0), timedelta(0)))
        report = summarize_intervals([], window=iv(1, 2))
        self.assertEqual(report.gaps, [iv(1, 2)])
        self.assertEqual(report.uncovered, timedelta(hours=1))

    def test_deterministic(self) -> None:
        intervals = [iv(7, 9), iv(1, 2), iv(3, 5), iv(4, 6)]
        self.assertEqual(summarize_intervals(intervals), summarize_intervals(intervals[::-1]))


if __name__ == "__main__":
    unittest.main()
