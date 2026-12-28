import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_209 import (
    Interval,
    IntervalError,
    MergeReport,
    coerce_interval,
    gaps,
    intersect,
    merge,
    subtract,
    summarize,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_half_open_membership(self) -> None:
        interval = iv(9, 10)
        self.assertEqual(interval.duration, timedelta(hours=1))
        self.assertTrue(interval.contains(at(9)))
        self.assertTrue(interval.contains(at(9, 59)))
        self.assertFalse(interval.contains(at(10)))
        self.assertFalse(interval.contains(at(8, 59)))

    def test_overlaps_excludes_touching(self) -> None:
        self.assertTrue(iv(9, 11).overlaps(iv(10, 12)))
        self.assertFalse(iv(9, 10).overlaps(iv(10, 11)))

    def test_accepts_iso_strings_and_normalizes_tzinfo(self) -> None:
        interval = Interval("2024-01-01T09:00:00Z", "2024-01-01T10:00:00+00:00")
        self.assertEqual(interval, iv(9, 10))
        self.assertIs(interval.start.tzinfo, UTC)

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            iv(9, 9)
        with self.assertRaises(IntervalError):
            iv(10, 9)

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaisesRegex(IntervalError, "naive"):
            Interval(datetime(2024, 1, 1, 9), at(10))
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaisesRegex(IntervalError, "zero UTC offset"):
            Interval(at(9), datetime(2024, 1, 1, 12, tzinfo=plus_one))
        with self.assertRaisesRegex(IntervalError, "zero UTC offset"):
            Interval("2024-01-01T09:00:00+02:00", at(10))

    def test_rejects_bad_types_and_strings(self) -> None:
        for bad in (None, 0, 1.5, True, "not-a-date", ""):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                Interval(bad, at(10))  # type: ignore[arg-type]

    def test_contains_validates_moment(self) -> None:
        with self.assertRaises(IntervalError):
            iv(9, 10).contains(datetime(2024, 1, 1, 9, 30))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestCoerceInterval(unittest.TestCase):
    def test_supported_record_shapes(self) -> None:
        expected = iv(9, 10)
        records = (
            expected,
            (at(9), at(10)),
            [at(9), at(10)],
            {"start": "2024-01-01T09:00:00Z", "end": at(10)},
        )
        for record in records:
            with self.subTest(record=record):
                self.assertEqual(coerce_interval(record), expected)

    def test_malformed_records(self) -> None:
        records = (
            {"start": at(9)},
            {"end": at(9)},
            {"start": at(9), "end": at(10), "label": "x"},
            (at(9),),
            (at(9), at(10), at(11)),
            "2024-01-01T09:00:00Z",
            42,
            None,
        )
        for record in records:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                coerce_interval(record)

    def test_missing_key_message(self) -> None:
        with self.assertRaisesRegex(IntervalError, "missing key\\(s\\): end"):
            coerce_interval({"start": at(9)})


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), ())

    def test_overlapping_touching_and_disjoint(self) -> None:
        result = merge([iv(13, 14), iv(9, 10), iv(10, 11), iv(10, 12), iv(15, 16)])
        self.assertEqual(result, (iv(9, 12), iv(13, 14), iv(15, 16)))

    def test_contained_and_duplicate(self) -> None:
        self.assertEqual(merge([iv(9, 17), iv(10, 11), iv(9, 17)]), (iv(9, 17),))

    def test_order_independent(self) -> None:
        records = [iv(1, 3), iv(2, 5), iv(7, 8), iv(6, 7), iv(10, 11)]
        expected = merge(records)
        self.assertEqual(merge(reversed(records)), expected)
        self.assertEqual(merge(sorted(records, key=lambda i: i.end, reverse=True)), expected)

    def test_microsecond_boundaries(self) -> None:
        tick = timedelta(microseconds=1)
        a = Interval(at(9), at(10))
        b = Interval(at(10) + tick, at(11))
        self.assertEqual(merge([a, b]), (a, b))
        self.assertEqual(gaps([a, b]), (Interval(at(10), at(10) + tick),))

    def test_accepts_generator_of_records(self) -> None:
        records = ({"start": at(h), "end": at(h + 1)} for h in (3, 1, 2))
        self.assertEqual(merge(records), (iv(1, 4),))

    def test_rejects_non_iterable_inputs(self) -> None:
        for bad in (None, 5, "abc", {"start": at(9), "end": at(10)}):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                merge(bad)  # type: ignore[arg-type]

    def test_propagates_malformed_record(self) -> None:
        with self.assertRaises(IntervalError):
            merge([iv(9, 10), (at(11),)])


class TestIntersect(unittest.TestCase):
    def test_basic(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(11, 14)]
        self.assertEqual(intersect(left, right), (iv(3, 5), iv(8, 9), iv(11, 12)))

    def test_symmetric(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(11, 14)]
        self.assertEqual(intersect(left, right), intersect(right, left))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect([iv(1, 2)], [iv(2, 3)]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect([], [iv(1, 2)]), ())
        self.assertEqual(intersect([iv(1, 2)], []), ())

    def test_one_spans_many(self) -> None:
        self.assertEqual(
            intersect([iv(0, 23)], [iv(5, 6), iv(1, 2), iv(3, 4)]),
            (iv(1, 2), iv(3, 4), iv(5, 6)),
        )


class TestSubtract(unittest.TestCase):
    def test_hole_in_middle(self) -> None:
        self.assertEqual(subtract([iv(1, 10)], [iv(3, 5)]), (iv(1, 3), iv(5, 10)))

    def test_multiple_removals_across_intervals(self) -> None:
        result = subtract([iv(1, 6), iv(8, 12)], [iv(0, 2), iv(4, 9), iv(11, 13)])
        self.assertEqual(result, (iv(2, 4), iv(9, 11)))

    def test_touching_removal_keeps_everything(self) -> None:
        self.assertEqual(subtract([iv(2, 4)], [iv(1, 2), iv(4, 5)]), (iv(2, 4),))

    def test_full_removal(self) -> None:
        self.assertEqual(subtract([iv(2, 4)], [iv(1, 5)]), ())
        self.assertEqual(subtract([iv(2, 4)], [iv(2, 4)]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract([], [iv(1, 2)]), ())
        self.assertEqual(subtract([iv(2, 3)], []), (iv(2, 3),))

    def test_removal_spanning_left_intervals(self) -> None:
        self.assertEqual(subtract([iv(1, 2), iv(3, 4), iv(5, 7)], [iv(1, 6)]), (iv(6, 7),))


class TestGapsAndTotals(unittest.TestCase):
    def test_interior_gaps(self) -> None:
        self.assertEqual(gaps([iv(9, 10), iv(12, 13), iv(10, 11)]), (iv(11, 12),))

    def test_no_gaps_for_empty_or_single(self) -> None:
        self.assertEqual(gaps([]), ())
        self.assertEqual(gaps([iv(1, 2)]), ())

    def test_gaps_within_window(self) -> None:
        self.assertEqual(
            gaps([iv(9, 10), iv(12, 13)], within=iv(8, 14)),
            (iv(8, 9), iv(10, 12), iv(13, 14)),
        )

    def test_gaps_within_window_empty_coverage(self) -> None:
        self.assertEqual(gaps([], within=(at(8), at(9))), (iv(8, 9),))

    def test_gaps_within_rejects_bad_window(self) -> None:
        with self.assertRaises(IntervalError):
            gaps([iv(1, 2)], within=(at(5), at(5)))

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4))
        self.assertEqual(total_duration([]), timedelta(0))


class TestSummarize(unittest.TestCase):
    def test_report(self) -> None:
        report = summarize([iv(12, 13), iv(9, 10), iv(9, 11)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(9, 11), iv(12, 13)),
                gaps=(iv(11, 12),),
                covered=timedelta(hours=3),
                uncovered=timedelta(hours=1),
            ),
        )
        self.assertEqual(report.span, iv(9, 13))

    def test_empty_report(self) -> None:
        report = summarize([])
        self.assertEqual(report.merged, ())
        self.assertEqual(report.gaps, ())
        self.assertEqual(report.covered, timedelta(0))
        self.assertEqual(report.uncovered, timedelta(0))
        self.assertIsNone(report.span)

    def test_report_within_window_clips_coverage(self) -> None:
        report = summarize([iv(6, 9), iv(11, 15)], within=iv(8, 12))
        self.assertEqual(report.merged, (iv(8, 9), iv(11, 12)))
        self.assertEqual(report.gaps, (iv(9, 11),))
        self.assertEqual(report.covered + report.uncovered, timedelta(hours=4))

    def test_window_totals_partition_window(self) -> None:
        window = iv(0, 23)
        report = summarize([iv(1, 2), iv(5, 9), iv(20, 23)], within=window)
        self.assertEqual(report.covered + report.uncovered, window.duration)
        self.assertEqual(report.gaps, (iv(0, 1), iv(2, 5), iv(9, 20)))


if __name__ == "__main__":
    unittest.main()
