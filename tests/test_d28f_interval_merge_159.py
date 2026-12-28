import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_159 import (
    Interval,
    IntervalError,
    IntervalReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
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
    def test_duration_and_normalised_utc(self) -> None:
        span = Interval("2026-12-19T01:00:00Z", "2026-12-19T03:30:00+00:00")
        self.assertEqual(span.start, at(1))
        self.assertEqual(span.end, at(3, 30))
        self.assertIs(span.start.tzinfo, UTC)
        self.assertEqual(span.duration, timedelta(hours=2, minutes=30))

    def test_smallest_positive_interval(self) -> None:
        start = at(0)
        span = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(span.duration, timedelta(microseconds=1))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = at(0)  # type: ignore[misc]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(at(1), at(1))
        with self.assertRaises(IntervalError):
            Interval(at(2), at(1))

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaisesRegex(IntervalError, "timezone-aware"):
            Interval(datetime(2026, 1, 1), at(1))
        with self.assertRaisesRegex(IntervalError, "must be UTC"):
            Interval("2026-12-19T01:00:00+01:00", "2026-12-19T05:00:00Z")

    def test_rejects_bad_strings_and_types(self) -> None:
        with self.assertRaisesRegex(IntervalError, "invalid ISO"):
            Interval("yesterday", "2026-12-19T05:00:00Z")
        with self.assertRaises(TypeError):
            Interval(1700000000, at(1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Interval(at(0), None)  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_mapping_record(self) -> None:
        span = parse_interval({"start": "2026-12-19T01:00:00Z", "end": at(2)})
        self.assertEqual(span, iv(1, 2))

    def test_interval_passthrough(self) -> None:
        span = iv(1, 2)
        self.assertIs(parse_interval(span), span)

    def test_malformed_records(self) -> None:
        with self.assertRaisesRegex(IntervalError, "missing keys: end"):
            parse_interval({"start": at(1)})
        with self.assertRaisesRegex(IntervalError, "unknown keys: label"):
            parse_interval({"start": at(1), "end": at(2), "label": "x"})
        with self.assertRaises(TypeError):
            parse_interval([at(1), at(2)])  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_overlapping_touching_and_disjoint(self) -> None:
        merged = merge_intervals([iv(8, 9), iv(1, 3), iv(2, 4), iv(4, 5), iv(6, 7)])
        self.assertEqual(merged, [iv(1, 5), iv(6, 7), iv(8, 9)])

    def test_contained_and_duplicate(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10)]), [iv(1, 10)])

    def test_order_independent(self) -> None:
        spans = [iv(5, 6), iv(1, 2), iv(3, 4), iv(2, 3)]
        self.assertEqual(merge_intervals(spans), merge_intervals(reversed(spans)))
        self.assertEqual(merge_intervals(spans), [iv(1, 4), iv(5, 6)])

    def test_accepts_generator_and_records(self) -> None:
        records = ({"start": at(h), "end": at(h + 1)} for h in (3, 1))
        self.assertEqual(merge_intervals(records), [iv(1, 2), iv(3, 4)])

    def test_rejects_single_value_instead_of_iterable(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals({"start": at(1), "end": at(2)})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_intervals("2026-12-19")  # type: ignore[arg-type]

    def test_malformed_item_raises(self) -> None:
        with self.assertRaises(IntervalError):
            merge_intervals([iv(1, 2), {"start": at(3), "end": at(3)}])
        with self.assertRaises(TypeError):
            merge_intervals([iv(1, 2), None])  # type: ignore[list-item]


class TestIntersectIntervals(unittest.TestCase):
    def test_partial_overlaps(self) -> None:
        result = intersect_intervals([iv(1, 5), iv(7, 10)], [iv(4, 8), iv(9, 12)])
        self.assertEqual(result, [iv(4, 5), iv(7, 8), iv(9, 10)])

    def test_touching_is_not_overlap(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_side(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_symmetric(self) -> None:
        a, b = [iv(0, 3), iv(5, 9)], [iv(2, 6), iv(8, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))


class TestSubtractIntervals(unittest.TestCase):
    def test_splits_and_trims(self) -> None:
        result = subtract_intervals([iv(0, 10), iv(12, 14)], [iv(2, 3), iv(5, 6), iv(9, 13)])
        self.assertEqual(result, [iv(0, 2), iv(3, 5), iv(6, 9), iv(13, 14)])

    def test_remove_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(0, 5)]), [])

    def test_nothing_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(3, 4)], []), [iv(3, 4)])
        self.assertEqual(subtract_intervals([iv(3, 4)], [iv(1, 3), iv(4, 5)]), [iv(3, 4)])

    def test_cut_spanning_multiple_base_spans(self) -> None:
        self.assertEqual(subtract_intervals([iv(0, 2), iv(4, 6)], [iv(1, 5)]), [iv(0, 1), iv(5, 6)])

    def test_empty_base(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])


class TestGapsAndTotals(unittest.TestCase):
    def test_interior_gaps(self) -> None:
        gaps = find_gaps([iv(5, 6), iv(1, 2), iv(2, 3)])
        self.assertEqual(gaps, [iv(3, 5)])

    def test_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), [])

    def test_gaps_within_window(self) -> None:
        gaps = find_gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8))
        self.assertEqual(gaps, [iv(0, 2), iv(3, 5), iv(6, 8)])
        self.assertEqual(find_gaps([], window={"start": at(0), "end": at(1)}), [iv(0, 1)])

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4)]), timedelta(hours=3))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_exact_microsecond_totals(self) -> None:
        start = at(0)
        tick = timedelta(microseconds=1)
        spans = [Interval(start, start + tick), Interval(start + 2 * tick, start + 3 * tick)]
        self.assertEqual(total_duration(spans), 2 * tick)
        self.assertEqual(find_gaps(spans), [Interval(start + tick, start + 2 * tick)])


class TestSummarizeIntervals(unittest.TestCase):
    def test_report_without_window(self) -> None:
        report = summarize_intervals([iv(6, 8), iv(1, 3), iv(2, 4)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(1, 4), iv(6, 8)),
                gaps=(iv(4, 6),),
                covered=timedelta(hours=5),
                gap_total=timedelta(hours=2),
            ),
        )

    def test_report_with_window_clips_coverage(self) -> None:
        report = summarize_intervals([iv(0, 3), iv(5, 12)], window=iv(1, 10))
        self.assertEqual(report.merged, (iv(1, 3), iv(5, 10)))
        self.assertEqual(report.gaps, (iv(3, 5),))
        self.assertEqual(report.covered + report.gap_total, iv(1, 10).duration)

    def test_empty_report(self) -> None:
        report = summarize_intervals([])
        self.assertEqual(report, IntervalReport((), (), timedelta(0), timedelta(0)))


if __name__ == "__main__":
    unittest.main()
