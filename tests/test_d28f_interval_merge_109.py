import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_109 import (
    Interval,
    IntervalError,
    MergeReport,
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
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(at(start_hour), at(end_hour))


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(1, 3).duration, timedelta(hours=2))

    def test_normalises_zero_offset_timezone(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        interval = Interval(datetime(2024, 1, 1, tzinfo=zero), datetime(2024, 1, 2, tzinfo=zero))
        self.assertIs(interval.start.tzinfo, UTC)
        self.assertIs(interval.end.tzinfo, UTC)

    def test_rejects_empty_or_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(at(1), at(1))
        with self.assertRaises(IntervalError):
            Interval(at(2), at(1))

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaisesRegex(IntervalError, "naive"):
            Interval(datetime(2024, 1, 1), at(1))

    def test_rejects_non_utc_offset(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaisesRegex(IntervalError, "zero UTC offset"):
            Interval(at(1), datetime(2024, 1, 1, 5, tzinfo=plus_one))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaisesRegex(IntervalError, "must be a datetime"):
            Interval("2024-01-01T00:00:00Z", at(1))  # type: ignore[arg-type]

    def test_is_ordered_and_frozen(self) -> None:
        self.assertLess(iv(1, 2), iv(1, 3))
        self.assertLess(iv(1, 3), iv(2, 3))
        with self.assertRaises(AttributeError):
            iv(1, 2).start = at(0)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_interval_passes_through(self) -> None:
        interval = iv(1, 2)
        self.assertIs(parse_interval(interval), interval)

    def test_pair_of_datetimes(self) -> None:
        self.assertEqual(parse_interval((at(1), at(2))), iv(1, 2))
        self.assertEqual(parse_interval([at(1), at(2)]), iv(1, 2))

    def test_mapping_with_iso_strings(self) -> None:
        record = {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00+00:00"}
        self.assertEqual(parse_interval(record), iv(1, 2))

    def test_rejects_wrong_mapping_keys(self) -> None:
        with self.assertRaisesRegex(IntervalError, "exactly the keys"):
            parse_interval({"start": at(1)})
        with self.assertRaisesRegex(IntervalError, "exactly the keys"):
            parse_interval({"start": at(1), "end": at(2), "label": "x"})

    def test_rejects_wrong_pair_length(self) -> None:
        with self.assertRaisesRegex(IntervalError, "pair"):
            parse_interval((at(1), at(2), at(3)))

    def test_rejects_unsupported_type(self) -> None:
        with self.assertRaisesRegex(IntervalError, "unsupported record type"):
            parse_interval("2024-01-01/2024-01-02")  # type: ignore[arg-type]

    def test_rejects_bad_iso_string(self) -> None:
        with self.assertRaisesRegex(IntervalError, "ISO-8601"):
            parse_interval({"start": "yesterday", "end": "2024-01-01T02:00:00Z"})

    def test_rejects_naive_iso_string(self) -> None:
        with self.assertRaisesRegex(IntervalError, "naive"):
            parse_interval(("2024-01-01T01:00:00", "2024-01-01T02:00:00Z"))

    def test_rejects_non_utc_iso_string(self) -> None:
        with self.assertRaisesRegex(IntervalError, "zero UTC offset"):
            parse_interval(("2024-01-01T01:00:00+02:00", "2024-01-01T05:00:00Z"))


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_overlapping_touching_and_disjoint(self) -> None:
        records = [iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 9)]
        self.assertEqual(merge_intervals(records), (iv(1, 6), iv(8, 9)))

    def test_contained_and_duplicate(self) -> None:
        self.assertEqual(merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10)]), (iv(1, 10),))

    def test_order_independent(self) -> None:
        records = [iv(7, 8), iv(1, 2), iv(3, 5), iv(4, 6)]
        expected = merge_intervals(records)
        self.assertEqual(merge_intervals(reversed(records)), expected)
        self.assertEqual(expected, (iv(1, 2), iv(3, 6), iv(7, 8)))

    def test_accepts_generator_of_mixed_records(self) -> None:
        records = (r for r in [iv(1, 2), (at(2), at(3)), {"start": "2024-01-01T05:00:00Z", "end": at(6)}])
        self.assertEqual(merge_intervals(records), (iv(1, 3), iv(5, 6)))

    def test_microsecond_boundary(self) -> None:
        tick = timedelta(microseconds=1)
        a = Interval(at(1), at(2))
        b = Interval(at(2) + tick, at(3))
        self.assertEqual(merge_intervals([a, b]), (a, b))
        self.assertEqual(find_gaps([a, b]), (Interval(at(2), at(2) + tick),))

    def test_error_reports_record_index(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"^record 1: start must be before end"):
            merge_intervals([iv(1, 2), (at(3), at(3))])

    def test_rejects_non_collection_inputs(self) -> None:
        for bad in ("2024-01-01", b"x", {"start": at(1), "end": at(2)}, iv(1, 2)):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(IntervalError, "iterable of interval records"):
                    merge_intervals(bad)  # type: ignore[arg-type]


class TestGapsAndDuration(unittest.TestCase):
    def test_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(6, 7), iv(1, 2), iv(3, 4)]), (iv(2, 3), iv(4, 6)))

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(1, 2), iv(2, 3)]), ())

    def test_gaps_empty_and_single(self) -> None:
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(find_gaps([iv(1, 2)]), ())

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 4), iv(2, 5), iv(7, 8)]), timedelta(hours=5))

    def test_total_duration_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))


class TestIntersectIntervals(unittest.TestCase):
    def test_basic(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(11, 14)]
        self.assertEqual(intersect_intervals(left, right), (iv(3, 5), iv(8, 9), iv(11, 12)))

    def test_is_symmetric(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(11, 14)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_disjoint_and_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(5, 6)]), ())
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())

    def test_one_spanning_many(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(0, 20)], [iv(1, 2), iv(4, 5)]),
            (iv(1, 2), iv(4, 5)),
        )

    def test_unmerged_inputs(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 3), iv(2, 6)], [iv(4, 8)]), (iv(4, 6),))

    def test_invalid_record(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(1, 2)], [("bad", "worse")])


class TestSubtractIntervals(unittest.TestCase):
    def test_punch_holes(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 10)], [iv(2, 3), iv(5, 7)]),
            (iv(0, 2), iv(3, 5), iv(7, 10)),
        )

    def test_cut_spanning_multiple_bases(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(0, 4), iv(6, 10)], [iv(3, 7)]),
            (iv(0, 3), iv(7, 10)),
        )

    def test_cut_edges_and_touching(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 5)], [iv(0, 2), iv(5, 8)]), (iv(2, 5),))
        self.assertEqual(subtract_intervals([iv(2, 5)], [iv(0, 3)]), (iv(3, 5),))
        self.assertEqual(subtract_intervals([iv(2, 5)], [iv(4, 9)]), (iv(2, 4),))

    def test_fully_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 5)], [iv(2, 5)]), ())
        self.assertEqual(subtract_intervals([iv(2, 5), iv(6, 7)], [iv(0, 10)]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(2, 5), iv(1, 2)], []), (iv(1, 5),))

    def test_duration_identity(self) -> None:
        base = [iv(0, 6), iv(8, 15)]
        removed = [iv(3, 9), iv(12, 13), iv(20, 22)]
        remaining = total_duration(subtract_intervals(base, removed))
        overlap = total_duration(intersect_intervals(base, removed))
        self.assertEqual(remaining + overlap, total_duration(base))


class TestSummarizeIntervals(unittest.TestCase):
    def test_report(self) -> None:
        report = summarize_intervals([iv(6, 8), iv(1, 3), iv(2, 4)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(1, 4), iv(6, 8)),
                gaps=(iv(4, 6),),
                total_duration=timedelta(hours=5),
                gap_duration=timedelta(hours=2),
                span=iv(1, 8),
            ),
        )
        assert report.span is not None
        self.assertEqual(report.total_duration + report.gap_duration, report.span.duration)

    def test_empty_report(self) -> None:
        self.assertEqual(
            summarize_intervals([]),
            MergeReport(merged=(), gaps=(), total_duration=timedelta(0), gap_duration=timedelta(0), span=None),
        )


if __name__ == "__main__":
    unittest.main()
