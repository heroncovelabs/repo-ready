import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30b_interval_merge_179 import (
    Interval,
    IntervalError,
    MergeResult,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> str:
    return f"2026-12-19T{hour:02d}:{minute:02d}:00Z"


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(ts(start_hour), ts(end_hour))


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        expected = datetime(2026, 12, 19, 8, 30, tzinfo=timezone.utc)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:00Z"), expected)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:00+00:00"), expected)

    def test_fraction_is_padded_to_microseconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-19T08:30:00.5Z").microsecond, 500000)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:00.000001Z").microsecond, 1)

    def test_boundary_values(self) -> None:
        self.assertEqual(
            parse_timestamp("0001-01-01T00:00:00Z"), datetime(1, 1, 1, tzinfo=timezone.utc)
        )
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z").day, 29)

    def test_accepts_utc_datetime_and_normalises_tzinfo(self) -> None:
        value = datetime(2026, 1, 1, tzinfo=timezone(timedelta(0)))
        parsed = parse_timestamp(value)
        self.assertEqual(parsed, value)
        self.assertIs(parsed.tzinfo, timezone.utc)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "",
            "2026-12-19",
            "2026-12-19T08:30:00",
            "2026-12-19T08:30Z",
            "2026-12-19 08:30:00Z",
            "2026-12-19T08:30:00z",
            "2026-12-19T08:30:00+01:00",
            "2026-12-19T08:30:00-00:00",
            "2026-12-19T08:30:00.Z",
            "2026-12-19T08:30:00.1234567Z",
            "2026-12-19T08:30:00Z\n",
            " 2026-12-19T08:30:00Z",
            "2026-12-19T08:30:00ZZ",
            "26-12-19T08:30:00Z",
            "２０２６-12-19T08:30:00Z",
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2026-00-10T00:00:00Z",
            "2026-13-10T00:00:00Z",
            "2026-12-00T00:00:00Z",
            "2026-12-32T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-12-19T24:00:00Z",
            "2026-12-19T23:60:00Z",
            "2026-12-19T23:59:60Z",
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)

    def test_rejects_naive_non_utc_and_non_string(self) -> None:
        bad = [
            datetime(2026, 1, 1),
            datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=2))),
            None,
            1766131200,
            True,
            b"2026-12-19T08:30:00Z",
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestInterval(unittest.TestCase):
    def test_duration_and_parsing(self) -> None:
        interval = Interval("2026-12-19T08:00:00Z", "2026-12-19T09:30:00+00:00")
        self.assertEqual(interval.duration, timedelta(hours=1, minutes=30))
        self.assertIsInstance(interval.start, datetime)

    def test_smallest_interval(self) -> None:
        interval = Interval("2026-12-19T08:00:00Z", "2026-12-19T08:00:00.000001Z")
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(ts(8), ts(8))
        with self.assertRaises(IntervalError):
            Interval(ts(9), ts(8))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            iv(8, 9).start = ts(7)  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_record_shapes(self) -> None:
        expected = iv(8, 9)
        self.assertIs(parse_interval(expected), expected)
        self.assertEqual(parse_interval({"start": ts(8), "end": ts(9)}), expected)
        self.assertEqual(parse_interval((ts(8), ts(9))), expected)
        self.assertEqual(parse_interval([ts(8), ts(9)]), expected)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            {"start": ts(8)},
            {"start": ts(8), "end": ts(9), "extra": 1},
            {"begin": ts(8), "end": ts(9)},
            {},
            (ts(8),),
            (ts(8), ts(9), ts(10)),
            [],
            ts(8),
            None,
            42,
            {"start": None, "end": ts(9)},
            (ts(9), ts(8)),
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = merge_intervals([])
        self.assertEqual(result, MergeResult((), (), timedelta(0), timedelta(0)))
        self.assertIsNone(result.span)

    def test_single_interval(self) -> None:
        result = merge_intervals([(ts(8), ts(9))])
        self.assertEqual(result.intervals, (iv(8, 9),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(hours=1))
        self.assertEqual(result.span, iv(8, 9))

    def test_merges_overlap_touch_and_containment_with_gaps(self) -> None:
        records = [
            (ts(14), ts(15)),
            {"start": ts(8), "end": ts(10)},
            iv(9, 11),
            (ts(11), ts(12)),
            (ts(17), ts(18)),
            (ts(14, 15), ts(14, 45)),
        ]
        result = merge_intervals(records)
        self.assertEqual(result.intervals, (iv(8, 12), iv(14, 15), iv(17, 18)))
        self.assertEqual(result.gaps, (iv(12, 14), iv(15, 17)))
        self.assertEqual(result.total, timedelta(hours=6))
        self.assertEqual(result.gap_total, timedelta(hours=4))
        self.assertEqual(result.span, iv(8, 18))

    def test_order_independent(self) -> None:
        records = [iv(10, 11), iv(8, 9), iv(8, 10), iv(13, 14)]
        expected = merge_intervals(records)
        self.assertEqual(merge_intervals(reversed(records)), expected)
        self.assertEqual(merge_intervals(iter(sorted(records))), expected)

    def test_duplicates_collapse(self) -> None:
        result = merge_intervals([iv(8, 9), iv(8, 9)])
        self.assertEqual(result.intervals, (iv(8, 9),))
        self.assertEqual(result.total, timedelta(hours=1))

    def test_microsecond_gap_is_reported_exactly(self) -> None:
        result = merge_intervals(
            [
                (ts(8), "2026-12-19T09:00:00Z"),
                ("2026-12-19T09:00:00.000001Z", ts(10)),
            ]
        )
        self.assertEqual(len(result.intervals), 2)
        self.assertEqual(result.gap_total, timedelta(microseconds=1))

    def test_crosses_day_boundary(self) -> None:
        result = merge_intervals(
            [("2026-12-31T23:00:00Z", "2027-01-01T00:00:00Z"), ("2027-01-01T00:00:00Z", "2027-01-01T01:00:00Z")]
        )
        self.assertEqual(result.total, timedelta(hours=2))
        self.assertEqual(len(result.intervals), 1)

    def test_invalid_record_reports_index(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"intervals\[1\]"):
            merge_intervals([iv(8, 9), (ts(10), "not-a-time")])

    def test_rejects_non_iterable_containers(self) -> None:
        for value in (None, 5, ts(8), b"x", {"start": ts(8), "end": ts(9)}):
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge_intervals(value)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(8, 10), iv(9, 11), iv(12, 13)]), timedelta(hours=4))

    def test_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))


class TestIntersectIntervals(unittest.TestCase):
    def test_overlaps(self) -> None:
        left = [iv(8, 12), iv(14, 18)]
        right = [iv(10, 15), iv(17, 20)]
        self.assertEqual(intersect_intervals(left, right), (iv(10, 12), iv(14, 15), iv(17, 18)))

    def test_is_symmetric(self) -> None:
        left = [iv(8, 12), iv(14, 18)]
        right = [iv(10, 15), iv(17, 20)]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right, left))

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(8, 9)], [iv(9, 10)]), ())

    def test_containment_and_unsorted_input(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(13, 14), iv(8, 12)], [iv(9, 10), iv(11, 13)]),
            (iv(9, 10), iv(11, 12)),
        )

    def test_empty_sides(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(8, 9)]), ())
        self.assertEqual(intersect_intervals([iv(8, 9)], []), ())

    def test_invalid_input_names_side(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"right\[0\]"):
            intersect_intervals([iv(8, 9)], [(ts(9), ts(8))])


class TestSubtractIntervals(unittest.TestCase):
    def test_punches_holes(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(8, 18)], [iv(10, 11), iv(13, 14)]),
            (iv(8, 10), iv(11, 13), iv(14, 18)),
        )

    def test_removes_edges_and_spanning_cuts(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(8, 12), iv(14, 16), iv(18, 20)], [iv(7, 9), iv(11, 15), iv(18, 20)]),
            (iv(9, 11), iv(15, 16)),
        )

    def test_touching_cut_leaves_interval_intact(self) -> None:
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(6, 8), iv(10, 12)]), (iv(8, 10),))

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(8, 10)]), ())
        self.assertEqual(subtract_intervals([iv(8, 10)], [iv(7, 11)]), ())

    def test_empty_sides(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(8, 9)]), ())
        self.assertEqual(subtract_intervals([iv(9, 10), iv(8, 9)], []), (iv(8, 10),))

    def test_base_is_coalesced_first(self) -> None:
        self.assertEqual(subtract_intervals([iv(8, 10), iv(9, 12)], [iv(10, 11)]), (iv(8, 10), iv(11, 12)))

    def test_invalid_input_names_side(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"remove\[0\]"):
            subtract_intervals([iv(8, 9)], [{"start": ts(8)}])
        with self.assertRaisesRegex(IntervalError, r"base\[0\]"):
            subtract_intervals([None], [])


if __name__ == "__main__":
    unittest.main()
