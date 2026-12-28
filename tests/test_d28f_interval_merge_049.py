import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_049 import (
    Interval,
    IntervalError,
    MergeReport,
    coerce_interval,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    merge_report,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=timezone.utc)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(ts(start_hour), ts(end_hour))


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_utc_datetime_and_strings(self) -> None:
        expected = ts(9, 30)
        for value in (
            expected,
            "2026-01-01T09:30:00Z",
            "2026-01-01T09:30:00+00:00",
            "  2026-01-01T09:30:00Z ",
        ):
            with self.subTest(value=value):
                parsed = parse_timestamp(value)
                self.assertEqual(parsed, expected)
                self.assertIs(parsed.tzinfo, timezone.utc)

    def test_normalises_zero_offset_tzinfo(self) -> None:
        other_utc = timezone(timedelta(0), "Zulu")
        parsed = parse_timestamp(datetime(2026, 1, 1, tzinfo=other_utc))
        self.assertIs(parsed.tzinfo, timezone.utc)

    def test_rejects_invalid_values(self) -> None:
        cases = [
            "not a time",
            "",
            "2026-01-01T09:30:00",
            "2026-01-01T09:30:00+02:00",
            datetime(2026, 1, 1),
            datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=-5))),
            1767225600,
            None,
            True,
        ]
        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    parse_timestamp(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestInterval(unittest.TestCase):
    def test_construction_and_duration(self) -> None:
        interval = Interval("2026-01-01T08:00:00Z", "2026-01-01T09:15:00Z")
        self.assertEqual(interval.start, ts(8))
        self.assertEqual(interval.end, ts(9, 15))
        self.assertEqual(interval.duration, timedelta(hours=1, minutes=15))

    def test_minimal_interval_is_allowed(self) -> None:
        start = ts(8)
        interval = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(ts(8), ts(8))
        with self.assertRaises(IntervalError):
            Interval(ts(9), ts(8))

    def test_overlaps_is_half_open(self) -> None:
        self.assertTrue(iv(8, 10).overlaps(iv(9, 11)))
        self.assertFalse(iv(8, 10).overlaps(iv(10, 11)))
        self.assertFalse(iv(10, 11).overlaps(iv(8, 10)))

    def test_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            iv(8, 9).start = ts(7)  # type: ignore[misc]

    def test_to_dict(self) -> None:
        self.assertEqual(
            iv(8, 9).to_dict(),
            {"start": "2026-01-01T08:00:00Z", "end": "2026-01-01T09:00:00Z"},
        )


class TestCoerceInterval(unittest.TestCase):
    def test_supported_shapes(self) -> None:
        expected = iv(8, 9)
        for record in (
            expected,
            (ts(8), ts(9)),
            [ts(8), ts(9)],
            {"start": "2026-01-01T08:00:00Z", "end": "2026-01-01T09:00:00Z"},
        ):
            with self.subTest(record=record):
                self.assertEqual(coerce_interval(record), expected)

    def test_malformed_records(self) -> None:
        cases = [
            {"start": ts(8)},
            {"end": ts(8)},
            {"start": ts(8), "end": ts(9), "label": "x"},
            (ts(8),),
            (ts(8), ts(9), ts(10)),
            "2026-01-01T08:00:00Z",
            42,
            None,
            {"start": "bogus", "end": ts(9)},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(IntervalError):
                    coerce_interval(record)


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(total_duration([]), timedelta(0))

    def test_merges_overlapping_and_adjacent(self) -> None:
        merged = merge_intervals([iv(12, 13), iv(8, 10), iv(9, 11), iv(11, 12), iv(15, 16)])
        self.assertEqual(merged, [iv(8, 13), iv(15, 16)])

    def test_contained_and_duplicate_intervals(self) -> None:
        self.assertEqual(merge_intervals([iv(8, 12), iv(9, 10), iv(8, 12)]), [iv(8, 12)])

    def test_ordering_is_deterministic(self) -> None:
        records = [iv(14, 15), iv(8, 9), iv(10, 11), iv(8, 9)]
        expected = [iv(8, 9), iv(10, 11), iv(14, 15)]
        self.assertEqual(merge_intervals(records), expected)
        self.assertEqual(merge_intervals(reversed(records)), expected)

    def test_accepts_generators_and_mixed_records(self) -> None:
        records = (r for r in [(ts(8), ts(9)), {"start": ts(9), "end": ts(10)}])
        self.assertEqual(merge_intervals(records), [iv(8, 10)])

    def test_rejects_non_iterable_containers(self) -> None:
        for records in ("2026-01-01T08:00:00Z", {"start": ts(8), "end": ts(9)}):
            with self.subTest(records=records):
                with self.assertRaises(IntervalError):
                    merge_intervals(records)  # type: ignore[arg-type]

    def test_malformed_member_raises(self) -> None:
        with self.assertRaises(IntervalError):
            merge_intervals([iv(8, 9), (ts(10), ts(9))])


class TestGapsAndDurations(unittest.TestCase):
    def test_find_gaps_is_exact(self) -> None:
        gaps = find_gaps([iv(8, 9), iv(10, 11), iv(13, 14)])
        self.assertEqual(gaps, [iv(9, 10), iv(11, 13)])

    def test_adjacent_intervals_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(8, 9), iv(9, 10)]), [])

    def test_microsecond_gap(self) -> None:
        end = ts(9)
        later = end + timedelta(microseconds=1)
        gaps = find_gaps([Interval(ts(8), end), Interval(later, ts(10))])
        self.assertEqual(gaps, [Interval(end, later)])

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(8, 10), iv(9, 11), iv(12, 13)]), timedelta(hours=4))

    def test_merge_report(self) -> None:
        report = merge_report([iv(13, 14), iv(8, 10), iv(9, 11)])
        self.assertIsInstance(report, MergeReport)
        self.assertEqual(report.intervals, (iv(8, 11), iv(13, 14)))
        self.assertEqual(report.gaps, (iv(11, 13),))
        self.assertEqual(report.covered, timedelta(hours=4))
        self.assertEqual(report.uncovered, timedelta(hours=2))
        self.assertEqual(report.span, iv(8, 14))
        self.assertEqual(
            report.to_dict(),
            {
                "intervals": [iv(8, 11).to_dict(), iv(13, 14).to_dict()],
                "gaps": [iv(11, 13).to_dict()],
                "covered_seconds": 14400.0,
                "uncovered_seconds": 7200.0,
            },
        )

    def test_merge_report_empty(self) -> None:
        report = merge_report([])
        self.assertEqual(report.intervals, ())
        self.assertEqual(report.gaps, ())
        self.assertEqual(report.covered, timedelta(0))
        self.assertEqual(report.uncovered, timedelta(0))
        self.assertIsNone(report.span)


class TestIntersect(unittest.TestCase):
    def test_basic_intersection(self) -> None:
        result = intersect_intervals([iv(8, 12), iv(14, 18)], [iv(10, 15), iv(17, 20)])
        self.assertEqual(result, [iv(10, 12), iv(14, 15), iv(17, 18)])

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(8, 10)], [iv(10, 12)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(8, 9)]), [])
        self.assertEqual(intersect_intervals([iv(8, 9)], []), [])

    def test_is_commutative_and_merges_inputs(self) -> None:
        left = [iv(9, 11), iv(8, 10)]
        right = [iv(10, 13), iv(7, 9)]
        self.assertEqual(intersect_intervals(left, right), [iv(8, 9), iv(10, 11)])
        self.assertEqual(intersect_intervals(right, left), [iv(8, 9), iv(10, 11)])

    def test_identical_inputs(self) -> None:
        self.assertEqual(intersect_intervals([iv(8, 9)], [iv(8, 9)]), [iv(8, 9)])


class TestSubtract(unittest.TestCase):
    def test_removes_middle(self) -> None:
        self.assertEqual(subtract_intervals([iv(8, 12)], [iv(9, 10)]), [iv(8, 9), iv(10, 12)])

    def test_removal_spanning_multiple_bases(self) -> None:
        result = subtract_intervals([iv(8, 10), iv(11, 13), iv(14, 16)], [iv(9, 15)])
        self.assertEqual(result, [iv(8, 9), iv(15, 16)])

    def test_multiple_removals_in_one_base(self) -> None:
        result = subtract_intervals([iv(8, 16)], [iv(13, 14), iv(9, 10), iv(11, 12)])
        self.assertEqual(result, [iv(8, 9), iv(10, 11), iv(12, 13), iv(14, 16)])

    def test_boundaries_are_half_open(self) -> None:
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(10, 12)]), [iv(8, 10)])
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(6, 8)]), [iv(8, 10)])
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(8, 10)]), [])
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(7, 11)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(8, 9)]), [])
        self.assertEqual(subtract_intervals([iv(8, 9)], []), [iv(8, 9)])

    def test_durations_are_consistent(self) -> None:
        base = [iv(8, 12), iv(13, 18)]
        remove = [iv(10, 14), iv(17, 20)]
        kept = total_duration(subtract_intervals(base, remove))
        shared = total_duration(intersect_intervals(base, remove))
        self.assertEqual(kept + shared, total_duration(base))

    def test_invalid_removal_raises(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals([iv(8, 9)], [{"start": ts(9)}])


if __name__ == "__main__":
    unittest.main()
