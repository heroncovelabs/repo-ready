import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_219 import (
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

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 19, hour, minute, tzinfo=UTC)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(at(start_hour), at(end_hour))


def spans(intervals: list[Interval]) -> list[tuple[int, int]]:
    return [(i.start.hour, i.end.hour) for i in intervals]


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        expected = datetime(2026, 12, 19, 8, 30, 15, tzinfo=UTC)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:15Z"), expected)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:15+00:00"), expected)

    def test_fractional_seconds(self) -> None:
        self.assertEqual(
            parse_timestamp("2026-12-19T08:30:15.5Z").microsecond, 500000
        )
        self.assertEqual(
            parse_timestamp("2026-12-19T08:30:15.000001Z").microsecond, 1
        )

    def test_boundary_values(self) -> None:
        self.assertEqual(
            parse_timestamp("0001-01-01T00:00:00Z"),
            datetime(1, 1, 1, tzinfo=UTC),
        )
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime.max.replace(tzinfo=UTC),
        )
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z").day, 29)

    def test_accepts_aware_utc_datetime(self) -> None:
        self.assertEqual(parse_timestamp(at(5)), at(5))
        zero = timezone(timedelta(0), "Zero")
        self.assertIs(parse_timestamp(at(5).replace(tzinfo=zero)).tzinfo, UTC)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "",
            "2026-12-19",
            "2026-12-19T08:30Z",
            "2026-12-19 08:30:15Z",
            "2026-12-19T08:30:15",
            "2026-12-19T08:30:15z",
            "2026-12-19T08:30:15+01:00",
            "2026-12-19T08:30:15-00:00",
            "2026-12-19T08:30:15.Z",
            "2026-12-19T08:30:15.1234567Z",
            "2026-12-19T08:30:15Z\n",
            " 2026-12-19T08:30:15Z",
            "26-12-19T08:30:15Z",
            "2026-1-19T08:30:15Z",
            "２026-12-19T08:30:15Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2026-00-19T00:00:00Z",
            "2026-13-19T00:00:00Z",
            "2026-12-00T00:00:00Z",
            "2026-12-32T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-12-19T24:00:00Z",
            "2026-12-19T23:60:00Z",
            "2026-12-19T23:59:60Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_naive_and_non_utc_datetimes(self) -> None:
        with self.assertRaises(IntervalError):
            parse_timestamp(datetime(2026, 12, 19))
        with self.assertRaises(IntervalError):
            parse_timestamp(at(5).astimezone(timezone(timedelta(hours=2))))

    def test_rejects_non_string_types(self) -> None:
        for value in (None, 0, 1.5, True, b"2026-12-19T08:30:15Z"):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration_and_string_bounds(self) -> None:
        interval = Interval("2026-12-19T01:00:00Z", "2026-12-19T03:30:00Z")  # type: ignore[arg-type]
        self.assertEqual(interval.start, at(1))
        self.assertEqual(interval.duration, timedelta(hours=2, minutes=30))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(at(1), at(1))
        with self.assertRaises(IntervalError):
            Interval(at(2), at(1))

    def test_smallest_interval(self) -> None:
        tick = Interval(at(1), at(1) + timedelta(microseconds=1))
        self.assertEqual(tick.duration, timedelta(microseconds=1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = at(0)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_mapping_and_passthrough(self) -> None:
        record = {"start": "2026-12-19T01:00:00Z", "end": at(2)}
        self.assertEqual(parse_interval(record), iv(1, 2))
        interval = iv(1, 2)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            "2026-12-19T01:00:00Z",
            ("2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z"),
            {},
            {"start": "2026-12-19T01:00:00Z"},
            {"end": "2026-12-19T01:00:00Z"},
            {"start": "2026-12-19T01:00:00Z", "end": "2026-12-19T02:00:00Z", "x": 1},
            {"start": "2026-12-19T01:00:00Z", "end": None},
            {"start": "bad", "end": "2026-12-19T02:00:00Z"},
            {"start": "2026-12-19T02:00:00Z", "end": "2026-12-19T01:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_merges_overlapping_touching_and_contained(self) -> None:
        merged = merge_intervals([iv(5, 7), iv(1, 3), iv(2, 4), iv(4, 5), iv(9, 12), iv(10, 11)])
        self.assertEqual(spans(merged), [(1, 7), (9, 12)])

    def test_keeps_disjoint_sorted(self) -> None:
        self.assertEqual(spans(merge_intervals([iv(8, 9), iv(1, 2)])), [(1, 2), (8, 9)])

    def test_order_independent(self) -> None:
        items = [iv(3, 6), iv(1, 2), iv(5, 8), iv(1, 2), iv(10, 11)]
        self.assertEqual(merge_intervals(items), merge_intervals(reversed(items)))

    def test_accepts_records_and_generators(self) -> None:
        records = ({"start": f"2026-12-19T0{h}:00:00Z", "end": f"2026-12-19T0{h + 2}:00:00Z"} for h in (1, 2))
        self.assertEqual(merge_intervals(records), [iv(1, 4)])

    def test_rejects_non_iterables_and_bad_items(self) -> None:
        for value in (None, 5, "abc", iv(1, 2), {"start": "x", "end": "y"}):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge_intervals(value)  # type: ignore[arg-type]
        with self.assertRaises(IntervalError):
            merge_intervals([iv(1, 2), {"start": "2026-12-19T01:00:00Z"}])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlaps(self) -> None:
        result = intersect_intervals([iv(1, 5), iv(8, 12)], [iv(3, 9), iv(11, 14)])
        self.assertEqual(spans(result), [(3, 5), (8, 9), (11, 12)])

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 3)], [iv(3, 5)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), [])
        self.assertEqual(intersect_intervals([iv(1, 2)], []), [])

    def test_containment_and_symmetry(self) -> None:
        a, b = [iv(1, 10)], [iv(2, 3), iv(5, 6)]
        self.assertEqual(spans(intersect_intervals(a, b)), [(2, 3), (5, 6)])
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(1, 2)], None)  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_punches_holes(self) -> None:
        result = subtract_intervals([iv(1, 10)], [iv(2, 3), iv(5, 7)])
        self.assertEqual(spans(result), [(1, 2), (3, 5), (7, 10)])

    def test_cut_spanning_multiple_bases(self) -> None:
        result = subtract_intervals([iv(1, 4), iv(6, 9)], [iv(3, 7)])
        self.assertEqual(spans(result), [(1, 3), (7, 9)])

    def test_touching_and_full_cover(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), [iv(2, 4)])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), [])
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(2, 4)]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), [])
        self.assertEqual(subtract_intervals([iv(2, 3)], []), [iv(2, 3)])

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals([{"start": "2026-12-19T01:00:00Z", "end": "nope"}], [])


class TestGapsAndTotals(unittest.TestCase):
    def test_gaps_between_intervals(self) -> None:
        self.assertEqual(spans(find_gaps([iv(6, 8), iv(1, 3), iv(3, 4)])), [(4, 6)])
        self.assertEqual(find_gaps([]), [])
        self.assertEqual(find_gaps([iv(1, 2)]), [])

    def test_gaps_within_window(self) -> None:
        window = {"start": "2026-12-19T00:00:00Z", "end": "2026-12-19T10:00:00Z"}
        gaps = find_gaps([iv(2, 3), iv(5, 12)], window)
        self.assertEqual(spans(gaps), [(0, 2), (3, 5)])
        self.assertEqual(find_gaps([], iv(1, 2)), [iv(1, 2)])

    def test_gaps_exact_to_the_microsecond(self) -> None:
        end = at(1) + timedelta(microseconds=1)
        gaps = find_gaps([Interval(at(0), at(1)), Interval(end, at(2))])
        self.assertEqual(gaps, [Interval(at(1), end)])
        self.assertEqual(gaps[0].duration, timedelta(microseconds=1))

    def test_rejects_bad_window(self) -> None:
        with self.assertRaises(IntervalError):
            find_gaps([iv(1, 2)], {"start": "2026-12-19T03:00:00Z"})

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        self.assertEqual(total_duration([iv(1, 4), iv(2, 5), iv(7, 8)]), timedelta(hours=5))

    def test_summary(self) -> None:
        report = summarize_intervals([iv(4, 6), iv(1, 3), iv(2, 3)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(1, 3), iv(4, 6)),
                gaps=(iv(3, 4),),
                covered=timedelta(hours=4),
                gap_total=timedelta(hours=1),
            ),
        )

    def test_summary_clipped_to_window(self) -> None:
        report = summarize_intervals([iv(0, 3), iv(5, 12)], window=iv(2, 10))
        self.assertEqual(spans(list(report.merged)), [(2, 3), (5, 10)])
        self.assertEqual(spans(list(report.gaps)), [(3, 5)])
        self.assertEqual(report.covered, timedelta(hours=6))
        self.assertEqual(report.gap_total, timedelta(hours=2))
        self.assertEqual(report.covered + report.gap_total, iv(2, 10).duration)

    def test_summary_empty(self) -> None:
        self.assertEqual(
            summarize_intervals([]),
            IntervalReport(merged=(), gaps=(), covered=timedelta(0), gap_total=timedelta(0)),
        )
        report = summarize_intervals([], window=iv(1, 3))
        self.assertEqual(report.gaps, (iv(1, 3),))
        self.assertEqual(report.gap_total, timedelta(hours=2))


if __name__ == "__main__":
    unittest.main()
