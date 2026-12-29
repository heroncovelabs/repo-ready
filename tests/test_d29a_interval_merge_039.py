import itertools
import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_039 import (
    Interval,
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

UTC = timezone.utc


def at(hour: int, minute: int = 0, microsecond: int = 0) -> datetime:
    return datetime(2026, 1, 1, hour, minute, 0, microsecond, tzinfo=UTC)


def span(start_hour: int, end_hour: int) -> Interval:
    return Interval(at(start_hour), at(end_hour))


class TestParseTimestamp(unittest.TestCase):
    def test_parses_z_and_zero_offset(self) -> None:
        expected = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
        self.assertEqual(parse_timestamp("2026-03-04T05:06:07Z"), expected)
        self.assertEqual(parse_timestamp("2026-03-04T05:06:07+00:00"), expected)
        self.assertIs(parse_timestamp("2026-03-04T05:06:07Z").tzinfo, UTC)

    def test_fraction_is_padded_to_microseconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00.5Z").microsecond, 500000)
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00.000001Z").microsecond, 1)

    def test_boundary_values(self) -> None:
        self.assertEqual(
            parse_timestamp("0001-01-01T00:00:00Z"), datetime(1, 1, 1, tzinfo=UTC)
        )
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
        )
        self.assertEqual(parse_timestamp("2028-02-29T00:00:00Z").day, 29)

    def test_malformed_strings_raise(self) -> None:
        for bad in (
            "",
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01 00:00:00Z",
            "2026-01-01t00:00:00Z",
            "2026-01-01T00:00:00z",
            "2026-01-01T00:00:00+01:00",
            "2026-01-01T00:00:00-00:00",
            "2026-01-01T00:00:00Z\n",
            " 2026-01-01T00:00:00Z",
            "2026-1-01T00:00:00Z",
            "2026-01-01T00:00Z",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00.1234567Z",
            "٢٠٢٦-01-01T00:00:00Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_out_of_range_fields_raise(self) -> None:
        for bad in (
            "0000-01-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-01-00T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-04-31T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:60Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_non_strings_raise(self) -> None:
        for bad in (None, 20260101, b"2026-01-01T00:00:00Z", at(0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration_is_exact(self) -> None:
        interval = Interval(at(1), at(2, 30, 1))
        self.assertEqual(interval.duration, timedelta(hours=1, minutes=30, microseconds=1))

    def test_shortest_interval_is_one_microsecond(self) -> None:
        self.assertEqual(Interval(at(0), at(0, 0, 1)).duration, timedelta(microseconds=1))

    def test_empty_and_inverted_raise(self) -> None:
        for start, end in ((at(1), at(1)), (at(2), at(1))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_naive_and_non_utc_raise(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        for start, end in (
            (datetime(2026, 1, 1), at(1)),
            (at(0), datetime(2026, 1, 1, 1)),
            (datetime(2026, 1, 1, 1, tzinfo=plus_one), at(2)),
            (at(0), datetime(2026, 1, 1, 3, tzinfo=plus_one)),
        ):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_non_datetime_bounds_raise(self) -> None:
        for start, end in (
            ("2026-01-01T00:00:00Z", at(1)),
            (date(2026, 1, 1), at(1)),
            (at(0), None),
            (at(0), 3600),
        ):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)  # type: ignore[arg-type]

    def test_zero_offset_timezone_is_normalized(self) -> None:
        named_utc = timezone(timedelta(0), "Zulu")
        interval = Interval(datetime(2026, 1, 1, tzinfo=named_utc), at(1))
        self.assertIs(interval.start.tzinfo, UTC)
        self.assertEqual(interval, span(0, 1))

    def test_is_frozen(self) -> None:
        interval = span(0, 1)
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(5)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_parses_string_and_datetime_records(self) -> None:
        self.assertEqual(
            parse_interval({"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00+00:00"}),
            span(0, 1),
        )
        self.assertEqual(parse_interval({"start": at(0), "end": "2026-01-01T01:00:00Z"}), span(0, 1))

    def test_interval_passes_through(self) -> None:
        interval = span(0, 1)
        self.assertIs(parse_interval(interval), interval)

    def test_malformed_records_raise(self) -> None:
        for record in (
            None,
            ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
            "2026-01-01T00:00:00Z",
            {},
            {"start": "2026-01-01T00:00:00Z"},
            {"end": "2026-01-01T01:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z", "label": "x"},
            {"start": "2026-01-01T00:00:00Z", "end": None},
            {"start": True, "end": "2026-01-01T01:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:00:00Z"},
            {"start": "2026-01-01T02:00:00Z", "end": "2026-01-01T01:00:00Z"},
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T25:00:00Z"},
            {1: "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals(iter(())), [])

    def test_merges_overlapping_contained_and_touching(self) -> None:
        self.assertEqual(
            merge_intervals([span(0, 2), span(1, 3), span(4, 5), span(5, 6), span(8, 10), span(8, 9)]),
            [span(0, 3), span(4, 6), span(8, 10)],
        )

    def test_keeps_intervals_separated_by_a_microsecond(self) -> None:
        first = Interval(at(0), at(1))
        second = Interval(at(1, 0, 1), at(2))
        self.assertEqual(merge_intervals([second, first]), [first, second])

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(merge_intervals([span(1, 2)] * 3), [span(1, 2)])

    def test_order_independent(self) -> None:
        items = [span(5, 7), span(0, 1), span(6, 9), span(1, 2), span(3, 4)]
        expected = [span(0, 2), span(3, 4), span(5, 9)]
        for order in itertools.permutations(items):
            with self.subTest(order=order):
                self.assertEqual(merge_intervals(order), expected)

    def test_accepts_mixed_records_and_generators(self) -> None:
        records = (
            r
            for r in (
                {"start": "2026-01-01T01:00:00Z", "end": "2026-01-01T02:00:00Z"},
                span(0, 1),
            )
        )
        self.assertEqual(merge_intervals(records), [span(0, 2)])

    def test_invalid_collections_raise(self) -> None:
        for bad in (
            None,
            "2026-01-01T00:00:00Z",
            b"",
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"},
            span(0, 1),
            5,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                merge_intervals(bad)  # type: ignore[arg-type]

    def test_malformed_record_in_list_raises(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([span(0, 1), {"start": "2026-01-01T02:00:00Z"}])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlaps(self) -> None:
        left = [span(0, 4), span(6, 10)]
        right = [span(2, 7), span(8, 9), span(11, 12)]
        expected = [span(2, 4), span(6, 7), span(8, 9)]
        self.assertEqual(intersect_intervals(left, right), expected)
        self.assertEqual(intersect_intervals(right, left), expected)

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [span(0, 1)]), [])
        self.assertEqual(intersect_intervals([span(0, 1)], []), [])
        self.assertEqual(intersect_intervals([], []), [])

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([span(0, 1)], [span(1, 2)]), [])

    def test_unmerged_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            intersect_intervals([span(3, 5), span(0, 2), span(1, 4)], [span(1, 6)]),
            [span(1, 5)],
        )

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            intersect_intervals([span(0, 1)], [{"start": "bad", "end": "bad"}])


class TestSubtractIntervals(unittest.TestCase):
    def test_removes_middle_and_edges(self) -> None:
        self.assertEqual(
            subtract_intervals([span(0, 10)], [span(0, 1), span(3, 4), span(9, 12)]),
            [span(1, 3), span(4, 9)],
        )

    def test_cut_spanning_several_base_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([span(0, 2), span(3, 5), span(6, 8)], [span(1, 7)]),
            [span(0, 1), span(7, 8)],
        )

    def test_nothing_removed_or_everything_removed(self) -> None:
        self.assertEqual(subtract_intervals([span(2, 3), span(0, 1)], []), [span(0, 1), span(2, 3)])
        self.assertEqual(subtract_intervals([span(1, 2)], [span(0, 3)]), [])
        self.assertEqual(subtract_intervals([], [span(0, 3)]), [])

    def test_touching_cut_leaves_base_intact(self) -> None:
        self.assertEqual(subtract_intervals([span(1, 2)], [span(0, 1), span(2, 3)]), [span(1, 2)])

    def test_microsecond_precision(self) -> None:
        self.assertEqual(
            subtract_intervals([span(0, 1)], [Interval(at(0, 0, 1), at(1))]),
            [Interval(at(0), at(0, 0, 1))],
        )


class TestFindGaps(unittest.TestCase):
    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(
            find_gaps([span(6, 8), span(0, 2), span(1, 3), span(4, 5)]),
            [span(3, 4), span(5, 6)],
        )

    def test_no_gaps(self) -> None:
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([span(0, 1)]), [])
        self.assertEqual(find_gaps([span(0, 1), span(1, 2)]), [])

    def test_window_includes_leading_and_trailing_gaps(self) -> None:
        self.assertEqual(
            find_gaps([span(2, 3), span(5, 6), span(10, 12)], within=span(1, 8)),
            [span(1, 2), span(3, 5), span(6, 8)],
        )

    def test_window_with_no_coverage_is_one_gap(self) -> None:
        self.assertEqual(find_gaps([], within=span(0, 4)), [span(0, 4)])
        self.assertEqual(find_gaps([span(5, 6)], within=span(0, 4)), [span(0, 4)])

    def test_fully_covered_window_has_no_gaps(self) -> None:
        self.assertEqual(find_gaps([span(0, 5)], within=span(1, 4)), [])

    def test_window_record_is_validated(self) -> None:
        self.assertEqual(
            find_gaps([span(1, 2)], within={"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T03:00:00Z"}),
            [span(0, 1), span(2, 3)],
        )
        with self.assertRaises(ValueError):
            find_gaps([span(1, 2)], within={"start": "2026-01-01T03:00:00Z", "end": "2026-01-01T00:00:00Z"})

    def test_within_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            find_gaps([span(0, 1)], span(0, 2))  # type: ignore[misc]


class TestTotalDuration(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(total_duration([span(0, 2), span(1, 3), span(5, 6)]), timedelta(hours=4))

    def test_exact_microseconds(self) -> None:
        intervals = [Interval(at(0), at(0, 0, 1)), Interval(at(1), at(1, 0, 999999))]
        self.assertEqual(total_duration(intervals), timedelta(microseconds=1_000_000))


class TestSummarizeIntervals(unittest.TestCase):
    def test_report_without_window(self) -> None:
        report = summarize_intervals([span(4, 5), span(0, 2), span(1, 3)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(span(0, 3), span(4, 5)),
                gaps=(span(3, 4),),
                covered=timedelta(hours=4),
                gap_total=timedelta(hours=1),
            ),
        )

    def test_report_with_window_clips_coverage(self) -> None:
        window = span(1, 10)
        report = summarize_intervals([span(0, 2), span(4, 6), span(9, 12)], within=window)
        self.assertEqual(report.merged, (span(1, 2), span(4, 6), span(9, 10)))
        self.assertEqual(report.gaps, (span(2, 4), span(6, 9)))
        self.assertEqual(report.covered, timedelta(hours=4))
        self.assertEqual(report.gap_total, timedelta(hours=5))
        self.assertEqual(report.covered + report.gap_total, window.duration)

    def test_empty_input(self) -> None:
        self.assertEqual(summarize_intervals([]), IntervalReport((), (), timedelta(0), timedelta(0)))
        report = summarize_intervals([], within=span(0, 2))
        self.assertEqual(report.gaps, (span(0, 2),))
        self.assertEqual(report.gap_total, timedelta(hours=2))

    def test_deterministic(self) -> None:
        items = [span(7, 8), span(0, 1), span(3, 5)]
        self.assertEqual(summarize_intervals(items), summarize_intervals(items[::-1]))

    def test_report_is_frozen(self) -> None:
        report = summarize_intervals([span(0, 1)])
        with self.assertRaises(FrozenInstanceError):
            report.covered = timedelta(0)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
