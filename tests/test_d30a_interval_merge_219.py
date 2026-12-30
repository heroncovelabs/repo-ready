import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_219 import (
    Interval,
    IntervalError,
    IntervalReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    summarize_intervals,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 30, hour, minute, tzinfo=timezone.utc)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(at(start_hour), at(end_hour))


def rec(start: str, end: str) -> dict[str, str]:
    return {"start": start, "end": end}


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-30T09:00:00Z"), at(9))
        self.assertEqual(parse_timestamp("2026-12-30T09:00:00+00:00"), at(9))

    def test_fractional_seconds(self) -> None:
        self.assertEqual(
            parse_timestamp("2026-12-30T09:00:00.5Z"),
            at(9).replace(microsecond=500000),
        )
        self.assertEqual(
            parse_timestamp("2026-12-30T09:00:00.000001Z"),
            at(9).replace(microsecond=1),
        )

    def test_boundary_values(self) -> None:
        self.assertEqual(
            parse_timestamp("0001-01-01T00:00:00Z"),
            datetime(1, 1, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z").day, 29)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "",
            "2026-12-30",
            "2026-12-30T09:00:00",
            "2026-12-30T09:00Z",
            "2026-12-30 09:00:00Z",
            "2026-12-30T09:00:00z",
            "2026-12-30T09:00:00+01:00",
            "2026-12-30T09:00:00-00:00",
            "2026-12-30T09:00:00.Z",
            "2026-12-30T09:00:00.1234567Z",
            "2026-12-30T09:00:00Z\n",
            " 2026-12-30T09:00:00Z",
            "26-12-30T09:00:00Z",
            "2026-1-30T09:00:00Z",
            "２０２６-12-30T09:00:00Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2026-00-30T09:00:00Z",
            "2026-13-30T09:00:00Z",
            "2026-12-00T09:00:00Z",
            "2026-12-32T09:00:00Z",
            "2025-02-29T09:00:00Z",
            "2026-12-30T24:00:00Z",
            "2026-12-30T09:60:00Z",
            "2026-12-30T09:00:60Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, at(9), b"2026-12-30T09:00:00Z"):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = Interval(at(9), at(10, 30))
        self.assertEqual(interval.duration, timedelta(hours=1, minutes=30))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(8)  # type: ignore[misc]

    def test_normalizes_zero_offset_tzinfo(self) -> None:
        zero = timezone(timedelta(0), "Zero")
        interval = Interval(at(9).replace(tzinfo=zero), at(10).replace(tzinfo=zero))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertEqual(interval, iv(9, 10))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(at(9), at(9))
        with self.assertRaises(IntervalError):
            Interval(at(10), at(9))

    def test_rejects_naive_non_utc_and_wrong_types(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        cases = [
            (datetime(2026, 12, 30, 9), at(10)),
            (at(9), datetime(2026, 12, 30, 10)),
            (at(9), at(10).replace(tzinfo=plus_one)),
            (date(2026, 12, 30), at(10)),
            ("2026-12-30T09:00:00Z", at(10)),
            (at(9), None),
        ]
        for start, end in cases:
            with self.subTest(start=start, end=end), self.assertRaises(IntervalError):
                Interval(start, end)  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_from_strings_and_datetimes(self) -> None:
        self.assertEqual(
            parse_interval(rec("2026-12-30T09:00:00Z", "2026-12-30T10:00:00Z")),
            iv(9, 10),
        )
        self.assertEqual(parse_interval({"start": at(9), "end": "2026-12-30T10:00:00Z"}), iv(9, 10))

    def test_passes_interval_through(self) -> None:
        interval = iv(9, 10)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            {},
            {"start": "2026-12-30T09:00:00Z"},
            {"end": "2026-12-30T10:00:00Z"},
            {"start": "2026-12-30T09:00:00Z", "end": "2026-12-30T10:00:00Z", "x": 1},
            {"start": "2026-12-30T09:00:00Z", "end": ""},
            {"start": None, "end": "2026-12-30T10:00:00Z"},
            {"start": 0, "end": 1},
            rec("2026-12-30T10:00:00Z", "2026-12-30T09:00:00Z"),
            rec("2026-12-30T09:00:00Z", "2026-12-30T09:00:00Z"),
            ("2026-12-30T09:00:00Z", "2026-12-30T10:00:00Z"),
            "2026-12-30T09:00:00Z/2026-12-30T10:00:00Z",
            None,
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)  # type: ignore[arg-type]

    def test_error_names_missing_and_unknown_keys(self) -> None:
        with self.assertRaisesRegex(IntervalError, "missing end; unknown 'stop'"):
            parse_interval({"start": "2026-12-30T09:00:00Z", "stop": "x"})


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_merges_overlapping_and_touching(self) -> None:
        merged = merge_intervals([iv(13, 14), iv(9, 11), iv(10, 12), iv(12, 13), iv(16, 17)])
        self.assertEqual(merged, [iv(9, 14), iv(16, 17)])

    def test_contained_and_duplicate(self) -> None:
        self.assertEqual(merge_intervals([iv(9, 17), iv(10, 11), iv(9, 17)]), [iv(9, 17)])

    def test_deterministic_regardless_of_order(self) -> None:
        items = [iv(15, 16), iv(9, 10), iv(11, 12), iv(9, 10)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))
        self.assertEqual(merge_intervals(items), [iv(9, 10), iv(11, 12), iv(15, 16)])

    def test_accepts_records_and_generators(self) -> None:
        records = (
            rec(f"2026-12-30T{h:02d}:00:00Z", f"2026-12-30T{h + 1:02d}:00:00Z")
            for h in (9, 10)
        )
        self.assertEqual(merge_intervals(records), [iv(9, 11)])

    def test_microsecond_gap_is_preserved(self) -> None:
        first = Interval(at(9), at(10) - timedelta(microseconds=1))
        self.assertEqual(merge_intervals([first, iv(10, 11)]), [first, iv(10, 11)])

    def test_rejects_bad_collections(self) -> None:
        for value in (None, "abc", b"abc", {"start": "x", "end": "y"}, 5):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge_intervals(value)  # type: ignore[arg-type]

    def test_error_reports_index(self) -> None:
        with self.assertRaisesRegex(IntervalError, "^interval 1: "):
            merge_intervals([iv(9, 10), {"start": "bad", "end": "bad"}])


class TestFindGaps(unittest.TestCase):
    def test_gaps_between_intervals(self) -> None:
        gaps = find_gaps([iv(14, 15), iv(9, 10), iv(11, 12), iv(10, 11)])
        self.assertEqual(gaps, [iv(12, 14)])

    def test_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(9, 10)]), [])
        self.assertEqual(find_gaps([iv(9, 10), iv(10, 11)]), [])

    def test_window_includes_leading_and_trailing(self) -> None:
        gaps = find_gaps([iv(10, 11), iv(12, 13)], window=iv(8, 15))
        self.assertEqual(gaps, [iv(8, 10), iv(11, 12), iv(13, 15)])

    def test_window_clips_intervals_outside(self) -> None:
        gaps = find_gaps([iv(6, 9), iv(14, 20)], window=rec("2026-12-30T08:00:00Z", "2026-12-30T16:00:00Z"))
        self.assertEqual(gaps, [iv(9, 14)])

    def test_empty_input_with_window_is_whole_window(self) -> None:
        self.assertEqual(find_gaps([], window=iv(8, 9)), [iv(8, 9)])

    def test_rejects_invalid_window(self) -> None:
        with self.assertRaises(IntervalError):
            find_gaps([iv(9, 10)], window={"start": "2026-12-30T09:00:00Z"})


class TestIntersectIntervals(unittest.TestCase):
    def test_overlaps(self) -> None:
        result = intersect_intervals([iv(9, 12), iv(14, 18)], [iv(11, 15), iv(17, 20)])
        self.assertEqual(result, [iv(11, 12), iv(14, 15), iv(17, 18)])

    def test_touching_does_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(10, 11)]), [])

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(9, 10)]), [])
        self.assertEqual(intersect_intervals([iv(9, 10)], []), [])

    def test_one_interval_spanning_many(self) -> None:
        result = intersect_intervals([iv(8, 20)], [iv(15, 16), iv(9, 10)])
        self.assertEqual(result, [iv(9, 10), iv(15, 16)])

    def test_symmetric(self) -> None:
        left = [iv(9, 12), iv(13, 17)]
        right = [iv(10, 14), iv(16, 18)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))


class TestSubtractIntervals(unittest.TestCase):
    def test_hole_in_middle(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 17)], [iv(12, 13)]), [iv(9, 12), iv(13, 17)])

    def test_trim_both_ends(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 17)], [iv(8, 10), iv(16, 18)]), [iv(10, 16)])

    def test_remove_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10), iv(11, 12)], [iv(8, 13)]), [])

    def test_touching_removal_keeps_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(8, 9), iv(10, 11)]), [iv(9, 10)])

    def test_cut_spanning_several_base_intervals(self) -> None:
        result = subtract_intervals([iv(8, 10), iv(11, 13), iv(14, 16)], [iv(9, 15)])
        self.assertEqual(result, [iv(8, 9), iv(15, 16)])

    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(9, 10)]), [])
        self.assertEqual(subtract_intervals([iv(10, 11), iv(9, 10)], []), [iv(9, 11)])


class TestTotalsAndSummary(unittest.TestCase):
    def test_total_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(9, 11), iv(10, 12), iv(14, 15)]), timedelta(hours=4))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_summary_without_window(self) -> None:
        report = summarize_intervals([iv(13, 14), iv(9, 11), iv(10, 12)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(9, 12), iv(13, 14)),
                gaps=(iv(12, 13),),
                covered=timedelta(hours=4),
                uncovered=timedelta(hours=1),
            ),
        )

    def test_summary_with_window_clips_coverage(self) -> None:
        report = summarize_intervals([iv(7, 9), iv(11, 12), iv(15, 18)], window=iv(8, 16))
        self.assertEqual(report.merged, (iv(8, 9), iv(11, 12), iv(15, 16)))
        self.assertEqual(report.gaps, (iv(9, 11), iv(12, 15)))
        self.assertEqual(report.covered, timedelta(hours=3))
        self.assertEqual(report.uncovered, timedelta(hours=5))
        self.assertEqual(report.covered + report.uncovered, iv(8, 16).duration)

    def test_summary_of_empty(self) -> None:
        report = summarize_intervals([])
        self.assertEqual(report, IntervalReport((), (), timedelta(0), timedelta(0)))
        windowed = summarize_intervals([], window=iv(9, 10))
        self.assertEqual(windowed.gaps, (iv(9, 10),))
        self.assertEqual(windowed.uncovered, timedelta(hours=1))


if __name__ == "__main__":
    unittest.main()
