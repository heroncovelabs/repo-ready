import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_019 import (
    Interval,
    IntervalError,
    MergeResult,
    format_timestamp,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_intervals,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def iv(start: str, end: str) -> Interval:
    return Interval(parse_timestamp(f"2026-01-01T{start}:00Z"), parse_timestamp(f"2026-01-01T{end}:00Z"))


def rec(start: str, end: str) -> dict[str, str]:
    return {"start": f"2026-01-01T{start}:00Z", "end": f"2026-01-01T{end}:00Z"}


class TestParseTimestamp(unittest.TestCase):
    def test_parses_z_and_offset_forms(self) -> None:
        expected = datetime(2026, 1, 1, 9, 30, tzinfo=timezone.utc)
        self.assertEqual(parse_timestamp("2026-01-01T09:30:00Z"), expected)
        self.assertEqual(parse_timestamp("2026-01-01T09:30:00+00:00"), expected)
        self.assertIs(parse_timestamp("2026-01-01T09:30:00Z").tzinfo, timezone.utc)

    def test_fractional_seconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00.5Z").microsecond, 500000)
        self.assertEqual(parse_timestamp("2026-01-01T00:00:00.000001Z").microsecond, 1)

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_timestamp("0001-01-01T00:00:00Z"), datetime(1, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z").day, 29)

    def test_rejects_malformed(self) -> None:
        for bad in (
            "",
            "2026-01-01",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00Z",
            "2026-01-01 00:00:00Z",
            "2026-01-01t00:00:00Z",
            "2026-01-01T00:00:00z",
            "2026-01-01T00:00:00Z\n",
            " 2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00+01:00",
            "2026-01-01T00:00:00-00:00",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00.1234567Z",
            "2026-1-01T00:00:00Z",
            "+2026-01-01T00:00:00Z",
            "２０２６-01-01T00:00:00Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                parse_timestamp(bad)

    def test_rejects_out_of_range_fields(self) -> None:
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
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                parse_timestamp(bad)

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 20260101, b"2026-01-01T00:00:00Z"):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                parse_timestamp(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))

    def test_format_round_trip(self) -> None:
        for text in ("2026-01-01T09:30:00Z", "2026-01-01T09:30:00.250000Z"):
            with self.subTest(text=text):
                self.assertEqual(format_timestamp(parse_timestamp(text)), text)


class TestInterval(unittest.TestCase):
    def test_duration_and_record(self) -> None:
        interval = iv("09:00", "10:30")
        self.assertEqual(interval.duration, timedelta(minutes=90))
        self.assertEqual(interval.to_record(), rec("09:00", "10:30"))

    def test_normalizes_equivalent_utc_tzinfo(self) -> None:
        zero = timezone(timedelta(0), "UTC+0")
        interval = Interval(datetime(2026, 1, 1, 9, tzinfo=zero), datetime(2026, 1, 1, 10, tzinfo=zero))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertEqual(interval, iv("09:00", "10:00"))

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            iv("09:00", "09:00")
        with self.assertRaises(IntervalError):
            iv("10:00", "09:00")

    def test_rejects_naive_and_non_utc(self) -> None:
        naive = datetime(2026, 1, 1, 9)
        plus_one = datetime(2026, 1, 1, 9, tzinfo=timezone(timedelta(hours=1)))
        later = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        for start in (naive, plus_one):
            with self.subTest(start=start), self.assertRaises(IntervalError):
                Interval(start, later)
        with self.assertRaises(IntervalError):
            Interval(datetime(2026, 1, 1, tzinfo=timezone.utc), naive.replace(hour=12))

    def test_rejects_non_datetime(self) -> None:
        for bad in (None, 0, 1.5, True, datetime(2026, 1, 1).date()):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                Interval(bad, datetime(2026, 1, 2, tzinfo=timezone.utc))  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        interval = iv("09:00", "10:00")
        with self.assertRaises(FrozenInstanceError):
            interval.start = interval.end  # type: ignore[misc]


class TestParseInterval(unittest.TestCase):
    def test_parses_record(self) -> None:
        self.assertEqual(parse_interval(rec("09:00", "10:00")), iv("09:00", "10:00"))

    def test_accepts_datetime_values_and_interval(self) -> None:
        interval = iv("09:00", "10:00")
        self.assertEqual(parse_interval({"start": interval.start, "end": interval.end}), interval)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        good = rec("09:00", "10:00")
        for bad in (
            None,
            "2026-01-01T09:00:00Z",
            ("2026-01-01T09:00:00Z", "2026-01-01T10:00:00Z"),
            {},
            {"start": good["start"]},
            {"end": good["end"]},
            {**good, "label": "x"},
            {"start": good["start"], "end": None},
            {"start": good["start"], "end": ""},
            {"start": good["start"], "end": "2026-01-01T10:00:00Z "},
            {"start": good["end"], "end": good["start"]},
        ):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                parse_interval(bad)

    def test_parse_intervals_reports_index(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"^record 1: "):
            parse_intervals([rec("09:00", "10:00"), {"start": "nope", "end": "nope"}])

    def test_parse_intervals_rejects_non_list_containers(self) -> None:
        for bad in ("abc", b"abc", rec("09:00", "10:00")):
            with self.subTest(bad=bad), self.assertRaises(IntervalError):
                parse_intervals(bad)  # type: ignore[arg-type]

    def test_parse_intervals_empty_and_generator(self) -> None:
        self.assertEqual(parse_intervals([]), [])
        records = (rec(s, e) for s, e in (("09:00", "10:00"), ("11:00", "12:00")))
        self.assertEqual(parse_intervals(records), [iv("09:00", "10:00"), iv("11:00", "12:00")])


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = merge_intervals([])
        self.assertEqual(result, MergeResult(intervals=(), gaps=(), total=timedelta(0), gap_total=timedelta(0)))
        self.assertIsNone(result.span)

    def test_single_interval(self) -> None:
        result = merge_intervals([rec("09:00", "10:00")])
        self.assertEqual(result.intervals, (iv("09:00", "10:00"),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(hours=1))
        self.assertEqual(result.span, iv("09:00", "10:00"))

    def test_merges_overlaps_and_reports_gaps(self) -> None:
        result = merge_intervals(
            [rec("13:00", "14:00"), rec("09:00", "10:00"), rec("09:30", "11:00"), rec("10:15", "10:45")]
        )
        self.assertEqual(result.intervals, (iv("09:00", "11:00"), iv("13:00", "14:00")))
        self.assertEqual(result.gaps, (iv("11:00", "13:00"),))
        self.assertEqual(result.total, timedelta(hours=3))
        self.assertEqual(result.gap_total, timedelta(hours=2))
        self.assertEqual(result.span, iv("09:00", "14:00"))
        self.assertEqual(result.total + result.gap_total, result.span.duration)

    def test_touching_intervals_merge(self) -> None:
        result = merge_intervals([rec("10:00", "11:00"), rec("09:00", "10:00")])
        self.assertEqual(result.intervals, (iv("09:00", "11:00"),))
        self.assertEqual(result.gaps, ())

    def test_one_microsecond_gap_is_reported(self) -> None:
        first = Interval(parse_timestamp("2026-01-01T09:00:00Z"), parse_timestamp("2026-01-01T10:00:00Z"))
        second = Interval(parse_timestamp("2026-01-01T10:00:00.000001Z"), parse_timestamp("2026-01-01T11:00:00Z"))
        result = merge_intervals([second, first])
        self.assertEqual(result.intervals, (first, second))
        self.assertEqual(result.gap_total, timedelta(microseconds=1))

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([rec("09:00", "12:00"), rec("10:00", "11:00"), rec("09:00", "12:00")])
        self.assertEqual(result.intervals, (iv("09:00", "12:00"),))
        self.assertEqual(result.total, timedelta(hours=3))

    def test_order_independent(self) -> None:
        records = [rec("15:00", "16:00"), rec("09:00", "10:00"), rec("09:30", "12:00"), rec("12:30", "13:00")]
        self.assertEqual(merge_intervals(records), merge_intervals(list(reversed(records))))

    def test_extreme_bounds(self) -> None:
        low = Interval(datetime.min.replace(tzinfo=timezone.utc), parse_timestamp("0001-01-02T00:00:00Z"))
        high = Interval(parse_timestamp("9999-12-31T00:00:00Z"), datetime.max.replace(tzinfo=timezone.utc))
        result = merge_intervals([high, low])
        self.assertEqual(result.intervals, (low, high))
        self.assertEqual(len(result.gaps), 1)

    def test_invalid_record_raises(self) -> None:
        with self.assertRaises(IntervalError):
            merge_intervals([rec("09:00", "10:00"), {"start": "2026-01-01T10:00:00Z"}])

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([rec("09:00", "11:00"), rec("10:00", "12:00")]), timedelta(hours=3))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            merge_intervals([]).total = timedelta(1)  # type: ignore[misc]


class TestIntersectIntervals(unittest.TestCase):
    def test_overlapping_sets(self) -> None:
        left = [rec("09:00", "12:00"), rec("14:00", "18:00")]
        right = [rec("11:00", "15:00"), rec("17:00", "19:00")]
        self.assertEqual(
            intersect_intervals(left, right),
            (iv("11:00", "12:00"), iv("14:00", "15:00"), iv("17:00", "18:00")),
        )

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([rec("09:00", "10:00")], [rec("10:00", "11:00")]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [rec("09:00", "10:00")]), ())
        self.assertEqual(intersect_intervals([rec("09:00", "10:00")], []), ())
        self.assertEqual(intersect_intervals([], []), ())

    def test_one_side_spanning_many(self) -> None:
        many = [rec("09:00", "10:00"), rec("11:00", "12:00"), rec("13:00", "14:00")]
        self.assertEqual(intersect_intervals([rec("08:00", "20:00")], many), tuple(parse_intervals(many)))

    def test_is_symmetric_and_order_independent(self) -> None:
        left = [rec("14:00", "18:00"), rec("09:00", "12:00")]
        right = [rec("17:00", "19:00"), rec("11:00", "15:00")]
        self.assertEqual(intersect_intervals(left, right), intersect_intervals(right[::-1], left[::-1]))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([rec("09:00", "10:00")], [None])


class TestSubtractIntervals(unittest.TestCase):
    def test_punches_holes(self) -> None:
        base = [rec("09:00", "17:00")]
        removed = [rec("12:00", "13:00"), rec("15:00", "15:30")]
        self.assertEqual(
            subtract_intervals(base, removed),
            (iv("09:00", "12:00"), iv("13:00", "15:00"), iv("15:30", "17:00")),
        )

    def test_trims_both_ends(self) -> None:
        base = [rec("09:00", "12:00")]
        removed = [rec("08:00", "10:00"), rec("11:00", "13:00")]
        self.assertEqual(subtract_intervals(base, removed), (iv("10:00", "11:00"),))

    def test_removal_covering_everything(self) -> None:
        base = [rec("09:00", "10:00"), rec("11:00", "12:00")]
        self.assertEqual(subtract_intervals(base, [rec("08:00", "13:00")]), ())

    def test_touching_removal_leaves_base(self) -> None:
        base = [rec("09:00", "10:00")]
        removed = [rec("08:00", "09:00"), rec("10:00", "11:00")]
        self.assertEqual(subtract_intervals(base, removed), (iv("09:00", "10:00"),))

    def test_one_removal_spanning_several_base_intervals(self) -> None:
        base = [rec("09:00", "10:00"), rec("11:00", "12:00"), rec("13:00", "14:00")]
        self.assertEqual(
            subtract_intervals(base, [rec("09:30", "13:30")]),
            (iv("09:00", "09:30"), iv("13:30", "14:00")),
        )

    def test_empty_inputs(self) -> None:
        base = [rec("10:00", "11:00"), rec("09:00", "10:00")]
        self.assertEqual(subtract_intervals(base, []), (iv("09:00", "11:00"),))
        self.assertEqual(subtract_intervals([], base), ())

    def test_subtract_and_intersect_partition_base(self) -> None:
        base = [rec("09:00", "12:00"), rec("14:00", "18:00")]
        other = [rec("11:00", "15:00"), rec("17:00", "19:00")]
        kept = total_duration(subtract_intervals(base, other))
        shared = total_duration(intersect_intervals(base, other))
        self.assertEqual(kept + shared, total_duration(base))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals([rec("09:00", "10:00")], [{"start": "x", "end": "y"}])


if __name__ == "__main__":
    unittest.main()
