import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_199 import (
    Interval,
    IntervalReport,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_intervals,
    report_intervals,
    subtract_intervals,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 30, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        span = iv(9, 11)
        self.assertEqual(span.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            span.start = at(8)  # type: ignore[misc]

    def test_zero_offset_tz_is_normalised(self) -> None:
        other_utc = timezone(timedelta(0), "Z")
        span = Interval(datetime(2026, 12, 30, 9, tzinfo=other_utc), datetime(2026, 12, 30, 10, tzinfo=other_utc))
        self.assertEqual(span, iv(9, 10))
        self.assertIs(span.start.tzinfo, timezone.utc)

    def test_invalid_bounds_raise(self) -> None:
        naive = datetime(2026, 12, 30, 9)
        offset = datetime(2026, 12, 30, 9, tzinfo=timezone(timedelta(hours=1)))
        cases = [
            (at(10), at(10)),
            (at(11), at(10)),
            (naive, at(10)),
            (at(8), naive),
            (offset, at(10)),
            (date(2026, 12, 30), at(10)),
            ("2026-12-30T09:00:00Z", at(10)),
            (None, at(10)),
        ]
        for start, end in cases:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_parses_z_and_offset_forms(self) -> None:
        self.assertEqual(
            parse_interval({"start": "2026-12-30T09:00:00Z", "end": "2026-12-30T10:00:00+00:00"}),
            iv(9, 10),
        )

    def test_fractional_seconds(self) -> None:
        span = parse_interval({"start": "2026-12-30T09:00:00.5Z", "end": "2026-12-30T09:00:00.999999Z"})
        self.assertEqual(span.duration, timedelta(microseconds=499999))

    def test_accepts_datetime_values(self) -> None:
        self.assertEqual(parse_interval({"start": at(9), "end": "2026-12-30T10:00:00Z"}), iv(9, 10))

    def test_boundary_timestamps(self) -> None:
        span = parse_interval({"start": "0001-01-01T00:00:00Z", "end": "9999-12-31T23:59:59.999999Z"})
        self.assertEqual(span.start.year, 1)
        self.assertEqual(span.end.year, 9999)

    def test_malformed_timestamps_raise(self) -> None:
        good = "2026-12-30T10:00:00Z"
        for bad in (
            "",
            "2026-12-30",
            "2026-12-30T09:00Z",
            "2026-12-30T09:00:00",
            "2026-12-30 09:00:00Z",
            "2026-12-30T09:00:00+01:00",
            "2026-12-30T09:00:00-00:00",
            "2026-12-30T09:00:00z",
            "2026-12-30T09:00:00Z\n",
            " 2026-12-30T09:00:00Z",
            "2026-12-30T09:00:00.Z",
            "2026-12-30T09:00:00.1234567Z",
            "2026-13-01T09:00:00Z",
            "2026-02-30T09:00:00Z",
            "2026-12-32T09:00:00Z",
            "2026-12-30T24:00:00Z",
            "2026-12-30T09:60:00Z",
            "2026-12-30T09:00:60Z",
            "٢026-12-30T09:00:00Z",
            "20261230T090000Z",
        ):
            for record in ({"start": bad, "end": good}, {"start": "2026-12-30T08:00:00Z", "end": bad}):
                with self.subTest(record=record), self.assertRaises(ValueError):
                    parse_interval(record)

    def test_malformed_records_raise(self) -> None:
        for record in (
            {},
            {"start": "2026-12-30T09:00:00Z"},
            {"end": "2026-12-30T09:00:00Z"},
            {"start": "2026-12-30T09:00:00Z", "end": "2026-12-30T10:00:00Z", "note": "x"},
            {"start": 1767085200, "end": "2026-12-30T10:00:00Z"},
            {"start": None, "end": "2026-12-30T10:00:00Z"},
            {"start": "2026-12-30T10:00:00Z", "end": "2026-12-30T10:00:00Z"},
            {"start": "2026-12-30T11:00:00Z", "end": "2026-12-30T10:00:00Z"},
            ["2026-12-30T09:00:00Z", "2026-12-30T10:00:00Z"],
            None,
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)  # type: ignore[arg-type]

    def test_parse_intervals_sorted_and_accepts_generator(self) -> None:
        records = (
            {"start": f"2026-12-30T{h:02d}:00:00Z", "end": f"2026-12-30T{h + 1:02d}:00:00Z"} for h in (12, 9, 10)
        )
        self.assertEqual(parse_intervals(records), [iv(9, 10), iv(10, 11), iv(12, 13)])
        self.assertEqual(parse_intervals([]), [])


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_overlapping_touching_and_contained(self) -> None:
        intervals = [iv(13, 14), iv(9, 11), iv(10, 12), iv(12, 13), iv(16, 18), iv(16, 17)]
        self.assertEqual(merge_intervals(intervals), [iv(9, 14), iv(16, 18)])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([iv(9, 10), iv(9, 10)]), [iv(9, 10)])

    def test_order_independent(self) -> None:
        intervals = [iv(15, 16), iv(9, 10), iv(11, 13), iv(12, 14)]
        self.assertEqual(merge_intervals(intervals), merge_intervals(reversed(intervals)))

    def test_rejects_non_intervals(self) -> None:
        for bad in ([(at(9), at(10))], [{"start": at(9), "end": at(10)}], [iv(9, 10), None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                merge_intervals(bad)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_overlaps(self) -> None:
        left = [iv(9, 12), iv(14, 18)]
        right = [iv(11, 15), iv(17, 20)]
        self.assertEqual(intersect_intervals(left, right), [iv(11, 12), iv(14, 15), iv(17, 18)])

    def test_touching_spans_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(10, 11)]), [])

    def test_empty_and_disjoint(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(9, 10)]), [])
        self.assertEqual(intersect_intervals([iv(9, 10)], []), [])
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(11, 12)]), [])

    def test_unmerged_inputs_and_symmetry(self) -> None:
        left = [iv(10, 12), iv(9, 11)]
        right = [iv(10, 11), iv(11, 13)]
        self.assertEqual(intersect_intervals(left, right), [iv(10, 12)])
        self.assertEqual(intersect_intervals(right, left), [iv(10, 12)])


class TestSubtract(unittest.TestCase):
    def test_cuts_middle_and_edges(self) -> None:
        base = [iv(8, 18)]
        removed = [iv(7, 9), iv(12, 13), iv(17, 19)]
        self.assertEqual(subtract_intervals(base, removed), [iv(9, 12), iv(13, 17)])

    def test_removing_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(8, 11)]), [])
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(9, 10)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(9, 10)]), [])
        self.assertEqual(subtract_intervals([iv(9, 10), iv(9, 11)], []), [iv(9, 11)])

    def test_touching_cut_leaves_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(10, 11), iv(8, 9)]), [iv(9, 10)])

    def test_one_cut_spans_several_bases(self) -> None:
        base = [iv(8, 10), iv(11, 13), iv(14, 16)]
        self.assertEqual(subtract_intervals(base, [iv(9, 15)]), [iv(8, 9), iv(15, 16)])

    def test_rejects_non_intervals(self) -> None:
        with self.assertRaises(ValueError):
            subtract_intervals([iv(9, 10)], ["2026-12-30"])  # type: ignore[list-item]


class TestGapsAndTotals(unittest.TestCase):
    def test_gaps_between_merged_spans(self) -> None:
        intervals = [iv(14, 15), iv(9, 10), iv(10, 11), iv(12, 13)]
        self.assertEqual(find_gaps(intervals), [iv(11, 12), iv(13, 14)])

    def test_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(9, 10), iv(10, 11)]), [])

    def test_gaps_within_window(self) -> None:
        intervals = [iv(10, 11), iv(13, 14)]
        self.assertEqual(find_gaps(intervals, within=iv(9, 15)), [iv(9, 10), iv(11, 13), iv(14, 15)])
        self.assertEqual(find_gaps([], within=iv(9, 15)), [iv(9, 15)])
        self.assertEqual(find_gaps([iv(8, 16)], within=iv(9, 15)), [])

    def test_exact_microsecond_gap(self) -> None:
        first = Interval(at(9), at(10))
        second = Interval(at(10) + timedelta(microseconds=1), at(11))
        (gap,) = find_gaps([second, first])
        self.assertEqual(gap.duration, timedelta(microseconds=1))

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        self.assertEqual(total_duration([iv(9, 11), iv(10, 12), iv(14, 15)]), timedelta(hours=4))

    def test_total_duration_across_days(self) -> None:
        span = Interval(at(23), at(23) + timedelta(days=2))
        self.assertEqual(total_duration([span]), timedelta(days=2))

    def test_invalid_window_raises(self) -> None:
        with self.assertRaises(ValueError):
            find_gaps([iv(9, 10)], within=(at(8), at(12)))  # type: ignore[arg-type]


class TestReport(unittest.TestCase):
    def test_report_without_window(self) -> None:
        report = report_intervals([iv(12, 13), iv(9, 10), iv(9, 11)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(9, 11), iv(12, 13)),
                gaps=(iv(11, 12),),
                covered=timedelta(hours=3),
                gap_total=timedelta(hours=1),
            ),
        )

    def test_report_clips_to_window(self) -> None:
        report = report_intervals([iv(7, 10), iv(12, 13), iv(16, 20)], within=iv(9, 17))
        self.assertEqual(report.merged, (iv(9, 10), iv(12, 13), iv(16, 17)))
        self.assertEqual(report.gaps, (iv(10, 12), iv(13, 16)))
        self.assertEqual(report.covered + report.gap_total, iv(9, 17).duration)

    def test_empty_report(self) -> None:
        self.assertEqual(report_intervals([]), IntervalReport((), (), timedelta(0), timedelta(0)))
        report = report_intervals([], within=iv(9, 10))
        self.assertEqual(report.gaps, (iv(9, 10),))
        self.assertEqual(report.gap_total, timedelta(hours=1))

    def test_report_is_deterministic(self) -> None:
        intervals = [iv(15, 16), iv(9, 10), iv(11, 13), iv(12, 14)]
        self.assertEqual(report_intervals(intervals), report_intervals(list(reversed(intervals))))


if __name__ == "__main__":
    unittest.main()
