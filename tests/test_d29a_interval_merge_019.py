import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d29a_interval_merge_019 import (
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


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 19, hour, minute, tzinfo=timezone.utc)


def iv(start_hour: int, end_hour: int) -> Interval:
    return Interval(ts(start_hour), ts(end_hour))


def rec(start: str, end: str) -> dict[str, str]:
    return {"start": start, "end": end}


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        expected = datetime(2026, 12, 19, 8, 30, 15, tzinfo=timezone.utc)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:15Z"), expected)
        self.assertEqual(parse_timestamp("2026-12-19T08:30:15+00:00"), expected)

    def test_fraction_is_padded_to_microseconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-19T00:00:00.5Z").microsecond, 500000)
        self.assertEqual(
            parse_timestamp("2026-12-19T00:00:00.000001Z").microsecond, 1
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

    def test_accepts_aware_utc_datetime(self) -> None:
        value = datetime(2026, 1, 1, tzinfo=timezone(timedelta(0)))
        self.assertEqual(parse_timestamp(value).tzinfo, timezone.utc)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "",
            "2026-12-19",
            "2026-12-19T08:30:15",
            "2026-12-19 08:30:15Z",
            "2026-12-19T08:30Z",
            "2026-12-19T08:30:15z",
            "2026-12-19T08:30:15Z\n",
            " 2026-12-19T08:30:15Z",
            "2026-12-19T08:30:15.Z",
            "2026-12-19T08:30:15.1234567Z",
            "2026-12-19T08:30:15+01:00",
            "2026-12-19T08:30:15-00:00",
            "26-12-19T08:30:15Z",
            "2026-1-19T08:30:15Z",
            "٢026-12-19T08:30:15Z",
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)

    def test_rejects_out_of_range_fields(self) -> None:
        bad = [
            "0000-01-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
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

    def test_rejects_non_utc_and_wrong_types(self) -> None:
        for value in [
            datetime(2026, 1, 1),
            datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=2))),
            None,
            1766102400,
            True,
            b"2026-12-19T08:30:15Z",
        ]:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                parse_timestamp(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = ts(0)  # type: ignore[misc]

    def test_rejects_empty_and_reversed(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(ts(1), ts(1))
        with self.assertRaises(IntervalError):
            Interval(ts(2), ts(1))

    def test_rejects_naive_non_utc_and_non_datetime(self) -> None:
        with self.assertRaises(IntervalError):
            Interval(datetime(2026, 1, 1), datetime(2026, 1, 2))
        with self.assertRaises(IntervalError):
            Interval(ts(1), datetime(2026, 12, 19, 5, tzinfo=timezone(timedelta(hours=1))))
        with self.assertRaises(IntervalError):
            Interval("2026-12-19T01:00:00Z", ts(2))  # type: ignore[arg-type]

    def test_minimal_interval(self) -> None:
        start = ts(0)
        interval = Interval(start, start + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))


class TestParseInterval(unittest.TestCase):
    def test_parses_mapping(self) -> None:
        interval = parse_interval(rec("2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z"))
        self.assertEqual(interval, iv(1, 2))

    def test_passes_interval_through(self) -> None:
        interval = iv(1, 2)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            "2026-12-19T01:00:00Z",
            ("2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z"),
            {},
            {"start": "2026-12-19T01:00:00Z"},
            {"end": "2026-12-19T02:00:00Z"},
            {
                "start": "2026-12-19T01:00:00Z",
                "end": "2026-12-19T02:00:00Z",
                "label": "x",
            },
            rec("2026-12-19T02:00:00Z", "2026-12-19T01:00:00Z"),
            rec("2026-12-19T01:00:00Z", "2026-12-19T01:00:00Z"),
            rec("2026-12-19T01:00:00Z", "not a time"),
            {"start": None, "end": "2026-12-19T02:00:00Z"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                parse_interval(record)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            merge_intervals([]), MergeResult(merged=(), gaps=(), total=timedelta())
        )

    def test_single_interval(self) -> None:
        result = merge_intervals([iv(1, 2)])
        self.assertEqual(result.merged, (iv(1, 2),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(hours=1))

    def test_merges_overlaps_and_reports_gaps(self) -> None:
        result = merge_intervals(
            [
                rec("2026-12-19T09:00:00Z", "2026-12-19T10:00:00Z"),
                rec("2026-12-19T01:00:00Z", "2026-12-19T03:00:00Z"),
                rec("2026-12-19T02:00:00Z", "2026-12-19T04:00:00Z"),
                rec("2026-12-19T06:00:00Z", "2026-12-19T07:00:00Z"),
            ]
        )
        self.assertEqual(result.merged, (iv(1, 4), iv(6, 7), iv(9, 10)))
        self.assertEqual(result.gaps, (iv(4, 6), iv(7, 9)))
        self.assertEqual(result.total, timedelta(hours=5))

    def test_touching_intervals_merge_without_gap(self) -> None:
        result = merge_intervals([iv(2, 3), iv(1, 2)])
        self.assertEqual(result.merged, (iv(1, 3),))
        self.assertEqual(result.gaps, ())

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10), iv(4, 5)])
        self.assertEqual(result.merged, (iv(1, 10),))
        self.assertEqual(result.total, timedelta(hours=9))

    def test_exact_microsecond_gap(self) -> None:
        result = merge_intervals(
            [
                rec("2026-12-19T00:00:00Z", "2026-12-19T00:00:01Z"),
                rec("2026-12-19T00:00:01.000001Z", "2026-12-19T00:00:02Z"),
            ]
        )
        self.assertEqual(len(result.merged), 2)
        self.assertEqual(result.gaps[0].duration, timedelta(microseconds=1))

    def test_order_independent(self) -> None:
        records = [iv(5, 6), iv(1, 2), iv(3, 4), iv(1, 3)]
        self.assertEqual(merge_intervals(records), merge_intervals(reversed(records)))

    def test_accepts_generator_and_mixed_records(self) -> None:
        result = merge_intervals(
            r for r in [iv(1, 2), rec("2026-12-19T02:00:00Z", "2026-12-19T03:00:00Z")]
        )
        self.assertEqual(result.merged, (iv(1, 3),))

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(IntervalError, r"record 1:"):
            merge_intervals([iv(1, 2), {"start": "bad", "end": "bad"}])

    def test_rejects_non_iterable_containers(self) -> None:
        for value in [None, 5, "2026-12-19T01:00:00Z", b"x", {"start": "a", "end": "b"}]:
            with self.subTest(value=value), self.assertRaises(IntervalError):
                merge_intervals(value)  # type: ignore[arg-type]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())

    def test_overlapping_ranges(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(1, 5), iv(7, 10)], [iv(3, 8), iv(9, 12)]),
            (iv(3, 5), iv(7, 8), iv(9, 10)),
        )

    def test_touching_ranges_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_disjoint_and_contained(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(3, 4)]), ())
        self.assertEqual(intersect_intervals([iv(1, 10)], [iv(2, 3)]), (iv(2, 3),))

    def test_unmerged_inputs_are_normalised(self) -> None:
        self.assertEqual(
            intersect_intervals([iv(3, 6), iv(1, 4)], [iv(2, 5), iv(5, 8)]),
            (iv(2, 6),),
        )

    def test_symmetric(self) -> None:
        a = [iv(1, 5), iv(7, 10)]
        b = [iv(3, 8), iv(9, 12)]
        self.assertEqual(intersect_intervals(a, b), intersect_intervals(b, a))

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(IntervalError):
            intersect_intervals([iv(1, 2)], [{"start": "x", "end": "y"}])
        with self.assertRaises(IntervalError):
            intersect_intervals(None, [iv(1, 2)])  # type: ignore[arg-type]


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(1, 2)], []), (iv(1, 2),))

    def test_hole_in_middle(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 10)], [iv(3, 4), iv(6, 7)]),
            (iv(1, 3), iv(4, 6), iv(7, 10)),
        )

    def test_trims_edges(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(2, 8)], [iv(1, 3), iv(7, 9)]), (iv(3, 7),)
        )

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 4)]), ())
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(2, 3)]), ())

    def test_touching_removal_keeps_interval(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(2, 3)], [iv(1, 2), iv(3, 4)]), (iv(2, 3),)
        )

    def test_one_removal_spans_several_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 3), iv(4, 6), iv(7, 9)], [iv(2, 8)]),
            (iv(1, 2), iv(8, 9)),
        )

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals([{"start": "2026-12-19T01:00:00Z"}], [])


class TestTotalDuration(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta())

    def test_overlaps_counted_once(self) -> None:
        self.assertEqual(
            total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4)
        )

    def test_exact_sub_second_total(self) -> None:
        records = [
            rec("2026-12-19T00:00:00Z", "2026-12-19T00:00:00.25Z"),
            rec("2026-12-19T00:00:01Z", "2026-12-19T00:00:01.000003Z"),
        ]
        self.assertEqual(total_duration(records), timedelta(microseconds=250003))


if __name__ == "__main__":
    unittest.main()
