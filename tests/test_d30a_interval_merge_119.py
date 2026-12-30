import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_119 import (
    Interval,
    IntervalError,
    MergeResult,
    format_timestamp,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 30, hour, minute, tzinfo=timezone.utc)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(ts(start_hour), ts(end_hour))


def rec(start: str, end: str) -> dict[str, str]:
    return {"start": start, "end": end}


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        expected = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        self.assertEqual(parse_timestamp("2026-01-02T03:04:05Z"), expected)
        self.assertEqual(parse_timestamp("2026-01-02T03:04:05+00:00"), expected)

    def test_fraction_is_padded_to_microseconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-02T03:04:05.5Z").microsecond, 500000)
        self.assertEqual(
            parse_timestamp("2026-01-02T03:04:05.000001Z").microsecond, 1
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
        for text in [
            "",
            "2026-01-02",
            "2026-01-02T03:04:05",
            "2026-01-02 03:04:05Z",
            "2026-01-02t03:04:05Z",
            "2026-01-02T03:04:05z",
            "2026-01-02T03:04:05+01:00",
            "2026-01-02T03:04:05-00:00",
            "2026-01-02T03:04:05Z\n",
            " 2026-01-02T03:04:05Z",
            "2026-01-02T03:04:05.Z",
            "2026-01-02T03:04:05.1234567Z",
            "2026-1-02T03:04:05Z",
            "2026-01-02T3:04:05Z",
            "２026-01-02T03:04:05Z",
        ]:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_out_of_range_fields(self) -> None:
        for text in [
            "0000-01-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-01-00T00:00:00Z",
            "2026-01-32T00:00:00Z",
            "2025-02-29T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:60Z",
        ]:
            with self.subTest(text=text), self.assertRaises(IntervalError):
                parse_timestamp(text)

    def test_rejects_non_strings(self) -> None:
        for value in [None, 0, b"2026-01-02T03:04:05Z"]:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)  # type: ignore[arg-type]

    def test_format_round_trips(self) -> None:
        for text in ["2026-01-02T03:04:05Z", "2026-01-02T03:04:05.000250Z"]:
            with self.subTest(text=text):
                self.assertEqual(format_timestamp(parse_timestamp(text)), text)


class TestInterval(unittest.TestCase):
    def test_accepts_strings_and_normalises_to_utc(self) -> None:
        offset_zero = timezone(timedelta(0), "UTC+0")
        interval = Interval(
            "2026-12-30T01:00:00+00:00",  # type: ignore[arg-type]
            datetime(2026, 12, 30, 2, tzinfo=offset_zero),
        )
        self.assertEqual(interval, iv(1, 2))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertIs(interval.end.tzinfo, timezone.utc)
        self.assertEqual(interval.duration, timedelta(hours=1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(1, 2).start = ts(0)  # type: ignore[misc]

    def test_to_dict(self) -> None:
        self.assertEqual(
            iv(1, 2).to_dict(),
            rec("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z"),
        )

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(ts(1), ts(1))
        with self.assertRaises(IntervalError):
            Interval(ts(2), ts(1))

    def test_rejects_naive_non_utc_and_wrong_types(self) -> None:
        cases = [
            (datetime(2026, 12, 30, 1), ts(2)),
            (ts(1), datetime(2026, 12, 30, 2)),
            (datetime(2026, 12, 30, 1, tzinfo=timezone(timedelta(hours=1))), ts(2)),
            (1, ts(2)),
            (ts(1), None),
            (ts(1), "not a time"),
        ]
        for start, end in cases:
            with self.subTest(start=start, end=end), self.assertRaises(IntervalError):
                Interval(start, end)  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_mapping_and_interval(self) -> None:
        self.assertEqual(
            parse_interval(rec("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z")),
            iv(1, 2),
        )
        interval = iv(3, 4)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        for record in [
            {"start": "2026-12-30T01:00:00Z"},
            {"end": "2026-12-30T01:00:00Z"},
            {},
            {
                "start": "2026-12-30T01:00:00Z",
                "end": "2026-12-30T02:00:00Z",
                "label": "x",
            },
            ("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z"),
            "2026-12-30T01:00:00Z",
            None,
        ]:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = merge_intervals([])
        self.assertEqual(result, MergeResult((), (), timedelta(0), timedelta(0)))
        self.assertIsNone(result.span)

    def test_merges_overlaps_and_reports_gaps(self) -> None:
        result = merge_intervals([iv(9, 10), iv(1, 3), iv(2, 4), iv(6, 7)])
        self.assertEqual(result.intervals, (iv(1, 4), iv(6, 7), iv(9, 10)))
        self.assertEqual(result.gaps, (iv(4, 6), iv(7, 9)))
        self.assertEqual(result.total, timedelta(hours=5))
        self.assertEqual(result.gap_total, timedelta(hours=4))
        self.assertEqual(result.span, iv(1, 10))

    def test_touching_intervals_merge_without_gap(self) -> None:
        result = merge_intervals([iv(1, 2), iv(2, 3)])
        self.assertEqual(result.intervals, (iv(1, 3),))
        self.assertEqual(result.gaps, ())

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10)])
        self.assertEqual(result.intervals, (iv(1, 10),))
        self.assertEqual(result.total, timedelta(hours=9))

    def test_exact_microsecond_gap(self) -> None:
        result = merge_intervals(
            [
                rec("2026-12-30T00:00:00Z", "2026-12-30T00:00:01Z"),
                rec("2026-12-30T00:00:01.000001Z", "2026-12-30T00:00:02Z"),
            ]
        )
        self.assertEqual(result.gap_total, timedelta(microseconds=1))
        self.assertEqual(result.total, timedelta(seconds=2, microseconds=-1))

    def test_order_independent(self) -> None:
        items = [iv(5, 6), iv(1, 2), iv(3, 4), iv(1, 3)]
        expected = merge_intervals(items)
        self.assertEqual(merge_intervals(reversed(items)), expected)
        self.assertEqual(merge_intervals(iter(sorted(items))), expected)

    def test_rejects_bad_collections(self) -> None:
        for records in [None, "abc", {"start": "x", "end": "y"}, 5]:
            with self.subTest(records=records), self.assertRaises(IntervalError):
                merge_intervals(records)  # type: ignore[arg-type]

    def test_reports_index_of_bad_record(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"intervals\[1\]"):
            merge_intervals([iv(1, 2), rec("2026-12-30T03:00:00Z", "bad")])

    def test_total_duration(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))
        self.assertEqual(total_duration([iv(1, 3), iv(2, 5)]), timedelta(hours=4))


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())

    def test_overlaps(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(1, 5), iv(8, 12)], [iv(3, 9), iv(11, 14)]),
            (iv(3, 5), iv(8, 9), iv(11, 12)),
        )

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(1, 3), iv(2, 6)], [iv(0, 4), iv(4, 10)]),
            (iv(1, 6),),
        )

    def test_is_symmetric(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9)]
        self.assertEqual(
            intersect_intervals(left, right), intersect_intervals(right, left)
        )

    def test_reports_side_of_bad_record(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"right\[0\]"):
            intersect_intervals([iv(1, 2)], [{"start": "x"}])


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(2, 3)], []), (iv(2, 3),))

    def test_splits_and_trims(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10)], [iv(2, 3), iv(5, 6), iv(9, 12)]),
            (iv(1, 2), iv(3, 5), iv(6, 9)),
        )

    def test_removing_everything(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(1, 5)]), ())
        self.assertEqual(subtract_intervals([iv(2, 4)], [iv(2, 4)]), ())

    def test_touching_removal_changes_nothing(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(2, 4)], [iv(0, 2), iv(4, 6)]), (iv(2, 4),)
        )

    def test_one_removal_spans_several_base_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 3), iv(4, 6), iv(7, 9)], [iv(2, 8)]),
            (iv(1, 2), iv(8, 9)),
        )

    def test_order_independent(self) -> None:
        base = [iv(7, 9), iv(1, 3), iv(4, 6)]
        removed = [iv(8, 12), iv(0, 1), iv(2, 5)]
        self.assertEqual(
            subtract_intervals(base, removed),
            subtract_intervals(sorted(base), sorted(removed, reverse=True)),
        )
        self.assertEqual(
            subtract_intervals(base, removed), (iv(1, 2), iv(5, 6), iv(7, 8))
        )

    def test_reports_side_of_bad_record(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"removed\[0\]"):
            subtract_intervals([iv(1, 2)], [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
