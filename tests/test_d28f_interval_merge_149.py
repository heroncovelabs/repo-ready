import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_149 import (
    Interval,
    IntervalError,
    MergeReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    summarize,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(iv(9, 11).duration, timedelta(hours=2))

    def test_normalizes_zero_offset_timezone(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        interval = Interval(datetime(2026, 1, 1, 9, tzinfo=zero), at(10))
        self.assertIs(interval.start.tzinfo, UTC)
        self.assertEqual(interval, iv(9, 10))

    def test_microsecond_interval_is_valid(self) -> None:
        start = at(9)
        interval = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(at(9), at(9))
        with self.assertRaises(IntervalError):
            Interval(at(10), at(9))

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(datetime(2026, 1, 1, 9), at(10))
        plus_one = timezone(timedelta(hours=1))
        with self.assertRaises(IntervalError):
            Interval(at(9), datetime(2026, 1, 1, 11, tzinfo=plus_one))

    def test_rejects_non_datetime(self) -> None:
        with self.assertRaises(IntervalError):
            Interval("2026-01-01T09:00:00Z", at(10))  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            Interval(at(9), 12345)  # type: ignore[arg-type]

    def test_interval_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestParsing(unittest.TestCase):
    def test_parse_timestamp_forms(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-01T09:00:00Z"), at(9))
        self.assertEqual(parse_timestamp(" 2026-01-01T09:00:00+00:00 "), at(9))
        self.assertEqual(parse_timestamp(at(9)), at(9))

    def test_parse_timestamp_rejects_bad_values(self) -> None:
        for value in ("", "not a time", "2026-01-01T09:00:00", "2026-01-01T09:00:00+02:00"):
            with self.subTest(value=value):
                with self.assertRaises(IntervalError):
                    parse_timestamp(value)

    def test_parse_interval(self) -> None:
        record = {"start": "2026-01-01T09:00:00Z", "end": at(10)}
        self.assertEqual(parse_interval(record), iv(9, 10))

    def test_parse_interval_malformed_records(self) -> None:
        cases = [
            ["2026-01-01T09:00:00Z", "2026-01-01T10:00:00Z"],
            {"start": "2026-01-01T09:00:00Z"},
            {"end": "2026-01-01T10:00:00Z"},
            {"start": None, "end": "2026-01-01T10:00:00Z"},
            {"start": 1, "end": 2},
            {"start": "garbage", "end": "2026-01-01T10:00:00Z"},
            {"start": "2026-01-01T10:00:00Z", "end": "2026-01-01T09:00:00Z"},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(IntervalError):
                    parse_interval(record)  # type: ignore[arg-type]

    def test_parse_interval_error_names_field(self) -> None:
        with self.assertRaisesRegex(IntervalError, "^end:"):
            parse_interval({"start": "2026-01-01T09:00:00Z", "end": "bad"})


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), ())

    def test_overlapping_touching_and_disjoint(self) -> None:
        result = merge_intervals([iv(13, 14), iv(9, 11), iv(10, 12), iv(12, 13), iv(16, 17)])
        self.assertEqual(result, (iv(9, 14), iv(16, 17)))

    def test_contained_and_duplicate(self) -> None:
        self.assertEqual(merge_intervals([iv(9, 17), iv(10, 11), iv(9, 17)]), (iv(9, 17),))

    def test_order_independent(self) -> None:
        items = [iv(15, 16), iv(9, 10), iv(12, 14), iv(13, 15)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))
        self.assertEqual(merge_intervals(items), (iv(9, 10), iv(12, 16)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(merge_intervals(iv(h, h + 1) for h in (9, 10)), (iv(9, 11),))

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"intervals\[1\]"):
            merge_intervals([iv(9, 10), (at(10), at(11))])  # type: ignore[list-item]
        with self.assertRaises(IntervalError):
            merge_intervals("abc")  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            merge_intervals({"start": at(9), "end": at(10)})  # type: ignore[arg-type]


class TestGaps(unittest.TestCase):
    def test_interior_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(14, 15), iv(9, 10), iv(11, 12)]), (iv(10, 11), iv(12, 14)))

    def test_touching_intervals_have_no_gap(self) -> None:
        self.assertEqual(find_gaps([iv(9, 10), iv(10, 11)]), ())

    def test_empty_and_single(self) -> None:
        self.assertEqual(find_gaps([]), ())
        self.assertEqual(find_gaps([iv(9, 10)]), ())

    def test_within_window(self) -> None:
        self.assertEqual(
            find_gaps([iv(10, 11), iv(13, 20)], within=iv(9, 17)),
            (iv(9, 10), iv(11, 13)),
        )

    def test_within_with_no_intervals_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], within=iv(9, 17)), (iv(9, 17),))

    def test_within_must_be_interval(self) -> None:
        with self.assertRaises(IntervalError):
            find_gaps([iv(9, 10)], within=(at(9), at(10)))  # type: ignore[arg-type]

    def test_exact_microsecond_gap(self) -> None:
        first = Interval(at(9), at(10) - timedelta(microseconds=1))
        gaps = find_gaps([first, iv(10, 11)])
        self.assertEqual(gaps, (Interval(at(10) - timedelta(microseconds=1), at(10)),))


class TestIntersect(unittest.TestCase):
    def test_basic(self) -> None:
        result = intersect_intervals([iv(9, 12), iv(14, 18)], [iv(11, 15), iv(17, 20)])
        self.assertEqual(result, (iv(11, 12), iv(14, 15), iv(17, 18)))

    def test_touching_does_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(10, 11)]), ())

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(9, 10)]), ())
        self.assertEqual(intersect_intervals([iv(9, 10)], []), ())

    def test_one_spans_many(self) -> None:
        result = intersect_intervals([iv(8, 20)], [iv(15, 16), iv(9, 10), iv(12, 13)])
        self.assertEqual(result, (iv(9, 10), iv(12, 13), iv(15, 16)))

    def test_symmetric(self) -> None:
        a = [iv(9, 12), iv(14, 18)]
        b = [iv(11, 15)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_invalid_items(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(9, 10)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_hole_in_middle(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 17)], [iv(12, 13)]), (iv(9, 12), iv(13, 17)))

    def test_multiple_cuts_and_pieces(self) -> None:
        result = subtract_intervals([iv(9, 12), iv(14, 18)], [iv(8, 10), iv(11, 15), iv(16, 17)])
        self.assertEqual(result, (iv(10, 11), iv(15, 16), iv(17, 18)))

    def test_fully_removed(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(8, 11)]), ())
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(9, 10)]), ())

    def test_touching_cut_leaves_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(10, 11), iv(8, 9)]), (iv(9, 10),))

    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(9, 10)]), ())
        self.assertEqual(subtract_intervals([iv(10, 12)], []), (iv(10, 12),))

    def test_base_is_merged_first(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 11), iv(10, 12)], []), (iv(9, 12),))


class TestTotals(unittest.TestCase):
    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(9, 11), iv(10, 12), iv(14, 15)]), timedelta(hours=4))

    def test_total_duration_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_summarize(self) -> None:
        report = summarize([iv(14, 15), iv(9, 11), iv(10, 12)])
        self.assertEqual(
            report,
            MergeReport(
                merged=(iv(9, 12), iv(14, 15)),
                gaps=(iv(12, 14),),
                covered=timedelta(hours=4),
                gap_total=timedelta(hours=2),
            ),
        )
        self.assertEqual(report.span, iv(9, 15))
        self.assertEqual(report.covered + report.gap_total, report.span.duration)

    def test_summarize_empty(self) -> None:
        report = summarize([])
        self.assertEqual(report.merged, ())
        self.assertEqual(report.gaps, ())
        self.assertEqual(report.covered, timedelta(0))
        self.assertEqual(report.gap_total, timedelta(0))
        self.assertIsNone(report.span)

    def test_spans_across_days(self) -> None:
        late = Interval(datetime(2025, 12, 31, 23, tzinfo=UTC), datetime(2026, 1, 1, 1, tzinfo=UTC))
        report = summarize([late, iv(2, 3)])
        self.assertEqual(report.covered, timedelta(hours=3))
        self.assertEqual(report.gaps, (iv(1, 2),))


if __name__ == "__main__":
    unittest.main()
