import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_179 import (
    Interval,
    MergeResult,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 30, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


def rec(start: str, end: str) -> dict[str, object]:
    return {"start": start, "end": end}


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(0)  # type: ignore[misc]

    def test_normalizes_zero_offset_to_utc(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        interval = Interval(datetime(2026, 1, 1, tzinfo=zero), datetime(2026, 1, 2, tzinfo=zero))
        self.assertIs(interval.start.tzinfo, timezone.utc)
        self.assertEqual(interval, Interval(datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 2, tzinfo=timezone.utc)))

    def test_smallest_interval(self) -> None:
        start = at(1)
        self.assertEqual(Interval(start, start + timedelta(microseconds=1)).duration, timedelta(microseconds=1))

    def test_rejects_empty_and_inverted(self) -> None:
        for start, end in ((at(1), at(1)), (at(2), at(1))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_rejects_naive_non_utc_and_non_datetime(self) -> None:
        plus_one = timezone(timedelta(hours=1))
        for start in (
            datetime(2026, 1, 1),
            datetime(2026, 1, 1, tzinfo=plus_one),
            "2026-01-01T00:00:00Z",
            None,
            0,
        ):
            with self.subTest(start=start), self.assertRaises(ValueError):
                Interval(start, at(1))  # type: ignore[arg-type]
            with self.subTest(end=start), self.assertRaises(ValueError):
                Interval(at(1), start)  # type: ignore[arg-type]


class TestParseTimestamp(unittest.TestCase):
    def test_valid_forms(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-30T01:00:00Z"), at(1))
        self.assertEqual(parse_timestamp("2026-12-30T01:00:00+00:00"), at(1))
        self.assertEqual(
            parse_timestamp("2026-12-30T01:00:00.5Z"),
            at(1) + timedelta(milliseconds=500),
        )
        self.assertEqual(
            parse_timestamp("2026-12-30T01:00:00.000001Z"),
            at(1) + timedelta(microseconds=1),
        )
        self.assertEqual(parse_timestamp(at(5)), at(5))

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_timestamp("0001-01-01T00:00:00Z"), datetime(1, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z"), datetime(2024, 2, 29, tzinfo=timezone.utc))

    def test_rejects_malformed_strings(self) -> None:
        for bad in (
            "",
            " 2026-12-30T01:00:00Z",
            "2026-12-30T01:00:00Z ",
            "2026-12-30T01:00:00Z\n",
            "2026-12-30T01:00:00",
            "2026-12-30 01:00:00Z",
            "2026-12-30t01:00:00z",
            "2026-12-30T01:00Z",
            "2026-12-30T01:00:00.Z",
            "2026-12-30T01:00:00.1234567Z",
            "2026-12-30T01:00:00+01:00",
            "2026-12-30T01:00:00-00:00",
            "2026-12-30T01:00:00ZZ",
            "26-12-30T01:00:00Z",
            "2026-1-30T01:00:00Z",
            "２０２６-12-30T01:00:00Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_rejects_out_of_range_fields(self) -> None:
        for bad in (
            "0000-01-01T00:00:00Z",
            "2026-00-01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-12-00T00:00:00Z",
            "2026-12-32T00:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-12-30T24:00:00Z",
            "2026-12-30T00:60:00Z",
            "2026-12-30T00:00:60Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_rejects_non_string_non_datetime(self) -> None:
        for bad in (None, 1767052800, 1.5, True, b"2026-12-30T01:00:00Z", datetime(2026, 1, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)


class TestParseInterval(unittest.TestCase):
    def test_record_and_interval(self) -> None:
        self.assertEqual(parse_interval(rec("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z")), iv(1, 2))
        self.assertEqual(parse_interval({"start": at(1), "end": "2026-12-30T02:00:00Z"}), iv(1, 2))
        interval = iv(3, 4)
        self.assertIs(parse_interval(interval), interval)

    def test_rejects_malformed_records(self) -> None:
        for bad in (
            None,
            "2026-12-30T01:00:00Z",
            ("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z"),
            {},
            {"start": "2026-12-30T01:00:00Z"},
            {"end": "2026-12-30T01:00:00Z"},
            {"start": "2026-12-30T01:00:00Z", "end": "2026-12-30T02:00:00Z", "label": "x"},
            {"begin": "2026-12-30T01:00:00Z", "end": "2026-12-30T02:00:00Z"},
            rec("2026-12-30T02:00:00Z", "2026-12-30T02:00:00Z"),
            rec("2026-12-30T03:00:00Z", "2026-12-30T02:00:00Z"),
            rec("2026-12-30T01:00:00Z", "later"),
            {"start": None, "end": "2026-12-30T02:00:00Z"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_interval(bad)  # type: ignore[arg-type]


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_intervals([]), MergeResult((), (), timedelta(0), timedelta(0)))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_merges_overlapping_touching_and_reports_gaps(self) -> None:
        result = merge_intervals([iv(1, 3), iv(2, 4), iv(4, 5), iv(7, 8), iv(10, 12), iv(10, 11)])
        self.assertEqual(result.intervals, (iv(1, 5), iv(7, 8), iv(10, 12)))
        self.assertEqual(result.gaps, (iv(5, 7), iv(8, 10)))
        self.assertEqual(result.covered, timedelta(hours=7))
        self.assertEqual(result.uncovered, timedelta(hours=4))

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10), iv(9, 10)])
        self.assertEqual(result.intervals, (iv(1, 10),))
        self.assertEqual(result.gaps, ())

    def test_microsecond_gap_is_exact(self) -> None:
        end = at(2)
        later = end + timedelta(microseconds=1)
        result = merge_intervals([Interval(at(1), end), Interval(later, at(3))])
        self.assertEqual(result.gaps, (Interval(end, later),))
        self.assertEqual(result.uncovered, timedelta(microseconds=1))

    def test_accepts_records_and_generators(self) -> None:
        records = (
            rec(f"2026-12-30T0{h}:00:00Z", f"2026-12-30T0{h + 1}:30:00+00:00") for h in (5, 1, 3)
        )
        result = merge_intervals(records)
        self.assertEqual(result.intervals, (Interval(at(1), at(2, 30)), Interval(at(3), at(4, 30)), Interval(at(5), at(6, 30))))
        self.assertEqual(result.gaps, (Interval(at(2, 30), at(3)), Interval(at(4, 30), at(5))))

    def test_order_independent(self) -> None:
        items = [iv(5, 6), iv(1, 2), iv(2, 3), iv(8, 9), iv(0, 1)]
        self.assertEqual(merge_intervals(items), merge_intervals(list(reversed(items))))
        self.assertEqual(merge_intervals(items), merge_intervals(sorted(items)))

    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4))

    def test_rejects_malformed_inputs(self) -> None:
        for bad in (
            "2026-12-30T01:00:00Z",
            rec("2026-12-30T01:00:00Z", "2026-12-30T02:00:00Z"),
            [iv(1, 2), None],
            [iv(1, 2), {"start": "2026-12-30T03:00:00Z"}],
            None,
            5,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                merge_intervals(bad)  # type: ignore[arg-type]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())

    def test_overlaps(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(0, 2), iv(4, 9), iv(11, 13)]
        expected = (iv(1, 2), iv(4, 5), iv(8, 9), iv(11, 12))
        self.assertEqual(intersect_intervals(left, right), expected)
        self.assertEqual(intersect_intervals(right, left), expected)

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(0, 1)]), ())

    def test_merges_each_side_first(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 3), iv(2, 6)], [iv(4, 5), iv(5, 8)]), (iv(4, 6),))

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(ValueError):
            intersect_intervals([iv(1, 2)], [rec("2026-12-30T05:00:00Z", "2026-12-30T04:00:00Z")])


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(2, 3), iv(1, 2)], []), (iv(1, 3),))

    def test_removes_middle_and_edges(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 10)], [iv(3, 4), iv(6, 7)]), (iv(1, 3), iv(4, 6), iv(7, 10)))
        self.assertEqual(subtract_intervals([iv(1, 10)], [iv(0, 2), iv(9, 11)]), (iv(2, 9),))

    def test_full_and_disjoint_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(0, 4)]), ())
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(1, 3)]), ())
        self.assertEqual(subtract_intervals([iv(1, 3)], [iv(3, 5), iv(0, 1)]), (iv(1, 3),))

    def test_one_cut_spans_several_base_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(1, 3), iv(4, 6), iv(7, 9)], [iv(2, 8)]),
            (iv(1, 2), iv(8, 9)),
        )

    def test_order_independent(self) -> None:
        base = [iv(7, 12), iv(1, 5)]
        removed = [iv(10, 11), iv(2, 3), iv(4, 8)]
        expected = (iv(1, 2), iv(3, 4), iv(8, 10), iv(11, 12))
        self.assertEqual(subtract_intervals(base, removed), expected)
        self.assertEqual(subtract_intervals(base[::-1], removed[::-1]), expected)

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(ValueError):
            subtract_intervals([{"start": "2026-12-30T01:00:00", "end": "2026-12-30T02:00:00Z"}], [])


if __name__ == "__main__":
    unittest.main()
