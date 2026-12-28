import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_099 import (
    Interval,
    MergeReport,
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
    def test_duration_and_normalised_utc(self) -> None:
        interval = Interval("2026-12-19T01:00:00Z", "2026-12-19T03:30:00+00:00")
        self.assertEqual(interval, Interval(at(1), at(3, 30)))
        self.assertEqual(interval.duration, timedelta(hours=2, minutes=30))
        self.assertIs(interval.start.tzinfo, timezone.utc)

    def test_smallest_interval_is_valid(self) -> None:
        start = at(0)
        interval = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_empty_or_reversed_raises(self) -> None:
        for start, end in ((at(1), at(1)), (at(2), at(1))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_naive_or_non_utc_raises(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        for start in (
            datetime(2026, 12, 19, 1),
            datetime(2026, 12, 19, 1, tzinfo=plus_two),
            "2026-12-19T01:00:00",
            "2026-12-19T01:00:00+02:00",
        ):
            with self.subTest(start=start), self.assertRaises(ValueError):
                Interval(start, at(5))  # type: ignore[arg-type]

    def test_bad_timestamp_types_raise(self) -> None:
        for start in ("", "yesterday", "2026-02-30T00:00:00Z", 1766106000, None):
            with self.subTest(start=start), self.assertRaises(ValueError):
                Interval(start, at(5))  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).end = at(3)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_accepts_interval_and_mapping(self) -> None:
        interval = iv(1, 2)
        self.assertIs(parse_interval(interval), interval)
        record = {"start": "2026-12-19T01:00:00Z", "end": at(2), "label": "ignored"}
        self.assertEqual(parse_interval(record), interval)

    def test_malformed_records_raise(self) -> None:
        for record in (
            {"start": "2026-12-19T01:00:00Z"},
            {"end": "2026-12-19T01:00:00Z"},
            {},
            ("2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z"),
            "2026-12-19T01:00:00Z",
            None,
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(total_duration([]), timedelta(0))

    def test_merges_overlapping_contained_and_adjacent(self) -> None:
        intervals = [iv(8, 9), iv(1, 3), iv(2, 4), iv(4, 5), iv(10, 12), iv(10, 11)]
        self.assertEqual(merge_intervals(intervals), [iv(1, 5), iv(8, 9), iv(10, 12)])

    def test_order_independent(self) -> None:
        intervals = [iv(5, 6), iv(1, 2), iv(3, 4), iv(1, 2)]
        self.assertEqual(merge_intervals(intervals), merge_intervals(intervals[::-1]))
        self.assertEqual(merge_intervals(intervals), [iv(1, 2), iv(3, 4), iv(5, 6)])

    def test_accepts_generator_of_records(self) -> None:
        records = ({"start": at(h), "end": at(h + 1)} for h in (3, 1, 2))
        self.assertEqual(merge_intervals(records), [iv(1, 4)])

    def test_invalid_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([iv(1, 2), {"start": at(3)}])

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4))


class TestFindGaps(unittest.TestCase):
    def test_reports_exact_gaps(self) -> None:
        intervals = [iv(1, 2), iv(2, 3), Interval(at(4, 30), at(5)), iv(7, 8)]
        self.assertEqual(find_gaps(intervals), [Interval(at(3), at(4, 30)), iv(5, 7)])

    def test_no_gaps_when_contiguous(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), [])
        self.assertEqual(find_gaps([iv(1, 2)]), [])


class TestIntersectIntervals(unittest.TestCase):
    def test_intersects_multiple_spans(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(0, 2), iv(4, 9), iv(11, 13)]
        self.assertEqual(
            intersect_intervals(left, right), [iv(1, 2), iv(4, 5), iv(8, 9), iv(11, 12)]
        )

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_is_symmetric(self) -> None:
        left = [iv(3, 7), iv(0, 1)]
        right = [iv(0, 4), iv(6, 8)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))
        self.assertEqual(intersect_intervals(left, right), [iv(0, 1), iv(3, 4), iv(6, 7)])


class TestSubtractIntervals(unittest.TestCase):
    def test_splits_and_trims(self) -> None:
        base = [iv(1, 10), iv(12, 14)]
        removed = [iv(0, 2), iv(4, 5), iv(9, 13)]
        self.assertEqual(subtract_intervals(base, removed), [iv(2, 4), iv(5, 9), iv(13, 14)])

    def test_full_removal_and_touching_cut(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), [])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(4, 5), iv(0, 2)]), [iv(2, 4)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(2, 3), iv(1, 2)], []), [iv(1, 3)])

    def test_durations_add_up(self) -> None:
        base = [iv(0, 10)]
        removed = [iv(2, 3), iv(5, 8)]
        kept = subtract_intervals(base, removed)
        overlap = intersect_intervals(base, removed)
        self.assertEqual(total_duration(kept) + total_duration(overlap), total_duration(base))

    def test_invalid_removed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            subtract_intervals([iv(1, 2)], [{"start": at(2), "end": at(1)}])


class TestSummarizeIntervals(unittest.TestCase):
    def test_report(self) -> None:
        report = summarize_intervals([iv(6, 7), iv(1, 3), iv(2, 4)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(1, 4), iv(6, 7)),
                gaps=(iv(4, 6),),
                total_duration=timedelta(hours=4),
                gap_duration=timedelta(hours=2),
            ),
        )

    def test_empty_report(self) -> None:
        self.assertEqual(
            summarize_intervals([]),
            MergeReport(merged=(), gaps=(), total_duration=timedelta(0), gap_duration=timedelta(0)),
        )


if __name__ == "__main__":
    unittest.main()
