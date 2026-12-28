import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_089 import (
    Interval,
    IntervalError,
    MergeReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    subtract_intervals,
    summarize,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(Interval(at(9), at(10, 30)).duration, timedelta(minutes=90))

    def test_smallest_positive_interval(self) -> None:
        tick = Interval(at(9), at(9) + timedelta(microseconds=1))
        self.assertEqual(tick.duration, timedelta(microseconds=1))

    def test_normalizes_equivalent_utc_tzinfo(self) -> None:
        zero = timezone(timedelta(0), "Z")
        item = Interval(datetime(2024, 1, 1, 9, tzinfo=zero), at(10))
        self.assertIs(item.start.tzinfo, timezone.utc)
        self.assertEqual(item, iv(9, 10))

    def test_rejects_empty_and_reversed(self) -> None:
        for start, end in ((at(9), at(9)), (at(10), at(9))):
            with self.subTest(start=start, end=end):
                with self.assertRaises(IntervalError):
                    Interval(start, end)

    def test_rejects_naive_and_non_utc(self) -> None:
        naive = datetime(2024, 1, 1, 9)
        offset = datetime(2024, 1, 1, 11, tzinfo=timezone(timedelta(hours=2)))
        for start in (naive, offset):
            with self.subTest(start=start):
                with self.assertRaises(IntervalError):
                    Interval(start, at(12))

    def test_rejects_non_datetime(self) -> None:
        for bad in ("2024-01-01T09:00:00Z", 0, None):
            with self.subTest(bad=bad):
                with self.assertRaises(IntervalError):
                    Interval(bad, at(10))  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_iso_strings(self) -> None:
        record = {"start": "2024-01-01T09:00:00Z", "end": "2024-01-01T10:00:00+00:00"}
        self.assertEqual(parse_interval(record), iv(9, 10))

    def test_datetime_values(self) -> None:
        self.assertEqual(parse_interval({"start": at(9), "end": at(10)}), iv(9, 10))

    def test_malformed_records(self) -> None:
        cases = [
            ["2024-01-01T09:00:00Z", "2024-01-01T10:00:00Z"],
            {"start": "2024-01-01T09:00:00Z"},
            {"end": "2024-01-01T10:00:00Z"},
            {"start": "not a time", "end": "2024-01-01T10:00:00Z"},
            {"start": "2024-01-01T09:00:00", "end": "2024-01-01T10:00:00Z"},
            {"start": "2024-01-01T09:00:00+01:00", "end": "2024-01-01T10:00:00Z"},
            {"start": 1704099600, "end": "2024-01-01T10:00:00Z"},
            {"start": "2024-01-01T10:00:00Z", "end": "2024-01-01T09:00:00Z"},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(IntervalError):
                    parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_overlapping_touching_and_contained(self) -> None:
        items = [iv(12, 13), iv(9, 11), iv(10, 12), iv(15, 18), iv(16, 17)]
        self.assertEqual(merge_intervals(items), (iv(9, 13), iv(15, 18)))

    def test_disjoint_kept_sorted(self) -> None:
        self.assertEqual(merge_intervals([iv(14, 15), iv(9, 10)]), (iv(9, 10), iv(14, 15)))

    def test_order_independent(self) -> None:
        items = [iv(9, 10), iv(10, 11), iv(13, 14), iv(12, 13), iv(16, 17)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(reversed(items)), expected)
        self.assertEqual(merge_intervals(items[2:] + items[:2]), expected)

    def test_duplicates(self) -> None:
        self.assertEqual(merge_intervals([iv(9, 10), iv(9, 10)]), (iv(9, 10),))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(h, h + 1) for h in (9, 10)), (iv(9, 11),))

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([iv(9, 10), (at(10), at(11))])  # type: ignore[list-item]


class TestFindGaps(unittest.TestCase):
    def test_gaps_between_merged(self) -> None:
        items = [iv(9, 10), iv(12, 13), iv(10, 11), iv(15, 16)]
        self.assertEqual(find_gaps(items), (iv(11, 12), iv(13, 15)))

    def test_touching_has_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(9, 10), iv(10, 11)]), ())

    def test_empty_and_single(self) -> None:
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(find_gaps([iv(9, 10)]), ())

    def test_microsecond_gap(self) -> None:
        end = at(10) + timedelta(microseconds=1)
        gaps = find_gaps([iv(9, 10), Interval(end, at(11))])
        self.assertEqual(gaps, (Interval(at(10), end),))


class TestIntersectIntervals(unittest.TestCase):
    def test_overlaps(self) -> None:
        left = [iv(9, 12), iv(14, 18)]
        right = [iv(11, 15), iv(17, 20)]
        self.assertEqual(
            intersect_intervals(left, right), (iv(11, 12), iv(14, 15), iv(17, 18))
        )

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(10, 11)]), ())

    def test_containment(self) -> None:
        result = intersect_intervals([iv(9, 17)], [iv(10, 11), iv(13, 14)])
        self.assertEqual(result, (iv(10, 11), iv(13, 14)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(9, 10)]), ())
        self.assertEqual(intersect_intervals([iv(9, 10)], []), ())

    def test_symmetric(self) -> None:
        left = [iv(9, 12), iv(14, 18)]
        right = [iv(11, 15), iv(17, 20)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))


class TestSubtractIntervals(unittest.TestCase):
    def test_punch_holes(self) -> None:
        result = subtract_intervals([iv(9, 17)], [iv(10, 11), iv(13, 14)])
        self.assertEqual(result, (iv(9, 10), iv(11, 13), iv(14, 17)))

    def test_cut_spanning_multiple_base_intervals(self) -> None:
        result = subtract_intervals([iv(9, 11), iv(12, 14)], [iv(10, 13)])
        self.assertEqual(result, (iv(9, 10), iv(13, 14)))

    def test_trim_edges(self) -> None:
        result = subtract_intervals([iv(9, 12)], [iv(8, 10), iv(11, 13)])
        self.assertEqual(result, (iv(10, 11),))

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(9, 10)]), ())
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(8, 11)]), ())

    def test_touching_removal_is_noop(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(8, 9), iv(10, 11)]), (iv(9, 10),))

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(9, 10)]), ())
        self.assertEqual(subtract_intervals([iv(10, 12)], []), (iv(10, 12),))

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            subtract_intervals([iv(9, 10)], ["bad"])  # type: ignore[list-item]


class TestDurations(unittest.TestCase):
    def test_total_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(9, 11), iv(10, 12)]), timedelta(hours=3))

    def test_total_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_summarize(self) -> None:
        report = summarize([iv(15, 16), iv(9, 11), iv(10, 12)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(9, 12), iv(15, 16)),
                gaps=(iv(12, 15),),
                span=iv(9, 16),
                input_count=3,
                covered=timedelta(hours=4),
                gap_total=timedelta(hours=3),
            ),
        )
        self.assertEqual(report.covered + report.gap_total, report.span.duration)

    def test_summarize_empty(self) -> None:
        report = summarize([])
        self.assertEqual(report.merged, ())
        self.assertEqual(report.gaps, ())
        self.assertIsNone(report.span)
        self.assertEqual(report.input_count, 0)
        self.assertEqual(report.covered, timedelta(0))
        self.assertEqual(report.gap_total, timedelta(0))

    def test_summarize_accepts_generator(self) -> None:
        report = summarize(iv(h, h + 1) for h in (9, 11))
        self.assertEqual(report.input_count, 2)
        self.assertEqual(report.gaps, (iv(10, 11),))


if __name__ == "__main__":
    unittest.main()
