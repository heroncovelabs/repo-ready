import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_239 import (
    Interval,
    IntervalReport,
    gaps,
    intersect,
    merge,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract,
    summarize,
    total_duration,
)

UTC = timezone.utc


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        self.assertEqual(parse_timestamp("2024-01-01T05:06:07Z"), datetime(2024, 1, 1, 5, 6, 7, tzinfo=UTC))
        self.assertEqual(parse_timestamp("2024-01-01T05:06:07+00:00"), datetime(2024, 1, 1, 5, 6, 7, tzinfo=UTC))

    def test_fractional_seconds(self) -> None:
        self.assertEqual(parse_timestamp("2024-01-01T00:00:00.25Z").microsecond, 250000)
        self.assertEqual(parse_timestamp("2024-01-01T00:00:00.000001Z").microsecond, 1)

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_timestamp("2024-02-29T23:59:59.999999Z").day, 29)
        self.assertEqual(parse_timestamp("0001-01-01T00:00:00Z").year, 1)
        self.assertEqual(parse_timestamp("9999-12-31T23:59:59Z").year, 9999)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "2024-01-01",
            "2024-01-01T00:00:00",
            "2024-01-01T00:00:00Z\n",
            " 2024-01-01T00:00:00Z",
            "2024-01-01 00:00:00Z",
            "2024-01-01T00:00:00+01:00",
            "2024-01-01T00:00:00-00:00",
            "2024-01-01T00:00:00.Z",
            "2024-01-01T00:00:00.1234567Z",
            "2024-1-01T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-00-01T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-01-32T00:00:00Z",
            "2024-01-01T24:00:00Z",
            "2024-01-01T00:60:00Z",
            "2024-01-01T00:00:60Z",
            "0000-01-01T00:00:00Z",
            "２０２４-01-01T00:00:00Z",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_timestamp(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 0, b"2024-01-01T00:00:00Z", ts(0)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_timestamp(value)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = ts(0)  # type: ignore[misc]

    def test_normalizes_zero_offset_tz(self) -> None:
        other_utc = timezone(timedelta(0), "Zulu")
        interval = Interval(ts(1).replace(tzinfo=other_utc), ts(2))
        self.assertIs(interval.start.tzinfo, UTC)

    def test_rejects_empty_and_reversed(self) -> None:
        for start, end in ((ts(1), ts(1)), (ts(2), ts(1))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_rejects_naive_and_non_utc(self) -> None:
        with self.assertRaises(ValueError):
            Interval(datetime(2024, 1, 1), ts(1))
        with self.assertRaises(ValueError):
            Interval(ts(0), datetime(2024, 1, 1, 5, tzinfo=timezone(timedelta(hours=1))))

    def test_rejects_non_datetime(self) -> None:
        for value in ("2024-01-01T00:00:00Z", 0, None, True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                Interval(value, ts(1))  # type: ignore[arg-type]


class TestParseRecords(unittest.TestCase):
    def test_parses_strings_and_datetimes(self) -> None:
        self.assertEqual(
            parse_interval({"start": "2024-01-01T01:00:00Z", "end": ts(2)}),
            iv(1, 2),
        )

    def test_parse_intervals_keeps_order(self) -> None:
        records = [
            {"start": "2024-01-01T03:00:00Z", "end": "2024-01-01T04:00:00Z"},
            {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
        ]
        self.assertEqual(parse_intervals(records), [iv(3, 4), iv(1, 2)])
        self.assertEqual(parse_intervals([]), [])

    def test_rejects_malformed_records(self) -> None:
        bad = [
            {"start": "2024-01-01T01:00:00Z"},
            {"end": "2024-01-01T01:00:00Z"},
            {},
            {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z", "x": 1},
            {"start": "2024-01-01T02:00:00Z", "end": "2024-01-01T01:00:00Z"},
            {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T01:00:00Z"},
            {"start": "nope", "end": "2024-01-01T01:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)

    def test_rejects_wrong_types(self) -> None:
        for record in (None, [], ("start", "end"), {"start": 1, "end": 2}):
            with self.subTest(record=record), self.assertRaises(TypeError):
                parse_interval(record)  # type: ignore[arg-type]

    def test_parse_intervals_reports_index(self) -> None:
        records = [
            {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z"},
            {"start": "2024-01-01T01:00:00Z"},
        ]
        with self.assertRaisesRegex(ValueError, r"^record 1: "):
            parse_intervals(records)
        with self.assertRaisesRegex(TypeError, r"^record 0: "):
            parse_intervals([None])  # type: ignore[list-item]

    def test_parse_intervals_rejects_non_iterable_shapes(self) -> None:
        for value in ("abc", b"abc", {"start": "x", "end": "y"}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_intervals(value)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(merge([]), [])

    def test_overlapping_adjacent_and_contained(self) -> None:
        self.assertEqual(merge([iv(5, 6), iv(1, 3), iv(2, 4), iv(4, 5), iv(8, 10), iv(8, 9)]), [iv(1, 6), iv(8, 10)])

    def test_order_independent_and_accepts_generators(self) -> None:
        items = [iv(7, 8), iv(1, 2), iv(3, 5), iv(4, 6)]
        expected = [iv(1, 2), iv(3, 6), iv(7, 8)]
        self.assertEqual(merge(items), expected)
        self.assertEqual(merge(reversed(items)), expected)
        self.assertEqual(merge(item for item in items), expected)

    def test_microsecond_gap_is_kept(self) -> None:
        a = Interval(ts(1), ts(2))
        b = Interval(ts(2) + timedelta(microseconds=1), ts(3))
        self.assertEqual(merge([a, b]), [a, b])

    def test_does_not_mutate_input(self) -> None:
        items = [iv(3, 4), iv(1, 2)]
        merge(items)
        self.assertEqual(items, [iv(3, 4), iv(1, 2)])

    def test_rejects_invalid_items(self) -> None:
        for value in ([iv(1, 2), None], [(ts(1), ts(2))], "ab", iv(1, 2)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                merge(value)  # type: ignore[arg-type]


class TestIntersect(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(
            intersect([iv(1, 5), iv(7, 10)], [iv(0, 2), iv(4, 8), iv(9, 12)]),
            [iv(1, 2), iv(4, 5), iv(7, 8), iv(9, 10)],
        )

    def test_touching_is_empty(self) -> None:
        self.assertEqual(intersect([iv(1, 2)], [iv(2, 3)]), [])

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect([], [iv(1, 2)]), [])
        self.assertEqual(intersect([iv(1, 2)], []), [])

    def test_unmerged_inputs(self) -> None:
        self.assertEqual(intersect([iv(3, 6), iv(1, 4)], [iv(2, 5)]), [iv(2, 5)])

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(TypeError):
            intersect([iv(1, 2)], [None])  # type: ignore[list-item]


class TestSubtract(unittest.TestCase):
    def test_splits_and_trims(self) -> None:
        self.assertEqual(
            subtract([iv(0, 10)], [iv(2, 3), iv(5, 7), iv(9, 12)]),
            [iv(0, 2), iv(3, 5), iv(7, 9)],
        )

    def test_removed_spanning_multiple_base(self) -> None:
        self.assertEqual(subtract([iv(0, 2), iv(3, 5), iv(6, 8)], [iv(1, 7)]), [iv(0, 1), iv(7, 8)])

    def test_full_removal_and_no_overlap(self) -> None:
        self.assertEqual(subtract([iv(1, 2)], [iv(0, 3)]), [])
        self.assertEqual(subtract([iv(1, 2)], [iv(2, 3), iv(0, 1)]), [iv(1, 2)])

    def test_empty_sides(self) -> None:
        self.assertEqual(subtract([], [iv(1, 2)]), [])
        self.assertEqual(subtract([iv(2, 3), iv(1, 2)], []), [iv(1, 3)])

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(TypeError):
            subtract(None, [])  # type: ignore[arg-type]


class TestGapsAndTotals(unittest.TestCase):
    def test_interior_gaps(self) -> None:
        self.assertEqual(gaps([iv(6, 8), iv(1, 3), iv(2, 4)]), [iv(4, 6)])
        self.assertEqual(gaps([iv(1, 2), iv(2, 3)]), [])
        self.assertEqual(gaps([]), [])

    def test_window_gaps(self) -> None:
        self.assertEqual(gaps([iv(2, 3), iv(5, 6)], window=iv(0, 8)), [iv(0, 2), iv(3, 5), iv(6, 8)])
        self.assertEqual(gaps([], window=iv(0, 1)), [iv(0, 1)])
        with self.assertRaises(TypeError):
            gaps([], window=(ts(0), ts(1)))  # type: ignore[arg-type]

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_summarize(self) -> None:
        report = summarize([iv(4, 5), iv(1, 2), iv(1, 3)])
        self.assertEqual(
            report,
            IntervalReport(
                merged=(iv(1, 3), iv(4, 5)),
                gaps=(iv(3, 4),),
                covered=timedelta(hours=3),
                uncovered=timedelta(hours=1),
            ),
        )

    def test_summarize_with_window_clips(self) -> None:
        report = summarize([iv(0, 2), iv(5, 12)], window=iv(1, 10))
        self.assertEqual(report.merged, (iv(1, 2), iv(5, 10)))
        self.assertEqual(report.gaps, (iv(2, 5),))
        self.assertEqual(report.covered + report.uncovered, iv(1, 10).duration)

    def test_summarize_empty(self) -> None:
        self.assertEqual(summarize([]), IntervalReport((), (), timedelta(0), timedelta(0)))
        with self.assertRaises(TypeError):
            summarize([], window="2024")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
