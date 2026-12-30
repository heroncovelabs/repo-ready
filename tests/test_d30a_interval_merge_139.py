import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d30a_interval_merge_139 import (
    Interval,
    MergeResult,
    find_gaps,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    parse_timestamp,
    subtract_intervals,
    total_duration,
)


def ts(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 30, hour, minute, tzinfo=timezone.utc)


def iv(start: int, end: int) -> Interval:
    return Interval(ts(start), ts(end))


def rec(start: str, end: str) -> dict[str, str]:
    return {"start": f"2026-12-30T{start}:00Z", "end": f"2026-12-30T{end}:00Z"}


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_z_and_zero_offset(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-30T09:00:00Z"), ts(9))
        self.assertEqual(parse_timestamp("2026-12-30T09:00:00+00:00"), ts(9))

    def test_fractional_seconds(self) -> None:
        self.assertEqual(parse_timestamp("2026-12-30T09:00:00.5Z").microsecond, 500000)
        self.assertEqual(parse_timestamp("2026-12-30T09:00:00.000001Z").microsecond, 1)

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_timestamp("0001-01-01T00:00:00Z"), datetime(1, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(
            parse_timestamp("9999-12-31T23:59:59.999999Z"),
            datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        )
        self.assertEqual(parse_timestamp("2024-02-29T00:00:00Z").day, 29)

    def test_accepts_utc_datetime(self) -> None:
        moment = datetime(2026, 12, 30, 9, tzinfo=timezone(timedelta(0)))
        parsed = parse_timestamp(moment)
        self.assertEqual(parsed, ts(9))
        self.assertIs(parsed.tzinfo, timezone.utc)

    def test_rejects_malformed_strings(self) -> None:
        for bad in (
            "",
            "2026-12-30",
            "2026-12-30T09:00:00",
            "2026-12-30T09:00:00Z\n",
            " 2026-12-30T09:00:00Z",
            "2026-12-30 09:00:00Z",
            "2026-12-30t09:00:00z",
            "2026-12-30T09:00Z",
            "2026-12-30T09:00:00.Z",
            "2026-12-30T09:00:00.1234567Z",
            "2026-12-30T09:00:00+01:00",
            "2026-12-30T09:00:00-00:00",
            "2026-1-30T09:00:00Z",
            "+2026-12-30T09:00:00Z",
            "2026-12-30T09:00:00ZZ",
            "２０２６-12-30T09:00:00Z",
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
            "2025-02-29T00:00:00Z",
            "2026-12-30T24:00:00Z",
            "2026-12-30T09:60:00Z",
            "2026-12-30T09:00:60Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)

    def test_rejects_non_utc_and_wrong_types(self) -> None:
        for bad in (
            datetime(2026, 12, 30, 9),
            datetime(2026, 12, 30, 9, tzinfo=timezone(timedelta(hours=1))),
            1767085200,
            None,
            True,
            b"2026-12-30T09:00:00Z",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_timestamp(bad)  # type: ignore[arg-type]


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(9, 11)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = ts(8)  # type: ignore[misc]

    def test_rejects_empty_or_reversed(self) -> None:
        for start, end in ((ts(9), ts(9)), (ts(10), ts(9))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)

    def test_rejects_non_datetime_and_non_utc(self) -> None:
        with self.assertRaises(ValueError):
            Interval("2026-12-30T09:00:00Z", ts(10))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Interval(datetime(2026, 12, 30, 9), ts(10))


class TestParseInterval(unittest.TestCase):
    def test_record_forms(self) -> None:
        expected = iv(9, 10)
        self.assertIs(parse_interval(expected), expected)
        self.assertEqual(parse_interval(rec("09:00", "10:00")), expected)
        self.assertEqual(parse_interval(("2026-12-30T09:00:00Z", "2026-12-30T10:00:00Z")), expected)
        self.assertEqual(parse_interval([ts(9), "2026-12-30T10:00:00+00:00"]), expected)

    def test_rejects_malformed_records(self) -> None:
        for bad in (
            None,
            "2026-12-30T09:00:00Z",
            {"start": "2026-12-30T09:00:00Z"},
            {"start": "2026-12-30T09:00:00Z", "end": "2026-12-30T10:00:00Z", "note": "x"},
            {"begin": "2026-12-30T09:00:00Z", "end": "2026-12-30T10:00:00Z"},
            ("2026-12-30T09:00:00Z",),
            ("2026-12-30T09:00:00Z", "2026-12-30T10:00:00Z", "2026-12-30T11:00:00Z"),
            ("2026-12-30T09:00:00Z", None),
            rec("10:00", "10:00"),
            rec("11:00", "10:00"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_interval(bad)


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_touching(self) -> None:
        result = merge_intervals(
            [rec("13:00", "14:00"), rec("09:00", "10:00"), rec("09:30", "10:30"), rec("10:30", "11:00")]
        )
        self.assertEqual(
            result,
            MergeResult(
                intervals=(iv(9, 11), iv(13, 14)),
                gaps=(iv(11, 13),),
                total=timedelta(hours=3),
                gap_total=timedelta(hours=2),
            ),
        )

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(9, 17), iv(10, 11), iv(9, 17)])
        self.assertEqual(result.intervals, (iv(9, 17),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(hours=8))

    def test_exact_gap_to_the_microsecond(self) -> None:
        result = merge_intervals(
            [
                ("2026-12-30T09:00:00Z", "2026-12-30T10:00:00Z"),
                ("2026-12-30T10:00:00.000001Z", "2026-12-30T11:00:00Z"),
            ]
        )
        self.assertEqual(len(result.intervals), 2)
        self.assertEqual(result.gap_total, timedelta(microseconds=1))

    def test_empty_input(self) -> None:
        self.assertEqual(
            merge_intervals([]),
            MergeResult(intervals=(), gaps=(), total=timedelta(0), gap_total=timedelta(0)),
        )

    def test_order_independent_and_generator_input(self) -> None:
        records = [rec("15:00", "16:00"), rec("09:00", "10:00"), rec("12:00", "13:00")]
        forward = merge_intervals(records)
        self.assertEqual(forward, merge_intervals(reversed(records)))
        self.assertEqual(forward, merge_intervals(r for r in records))
        self.assertEqual(forward.gaps, (iv(10, 12), iv(13, 15)))

    def test_rejects_malformed_collections(self) -> None:
        for bad in ("2026-12-30T09:00:00Z", rec("09:00", "10:00"), None, 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                merge_intervals(bad)  # type: ignore[arg-type]

    def test_one_bad_record_rejects_all(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([rec("09:00", "10:00"), {"start": "2026-12-30T25:00:00Z", "end": "x"}])


class TestTotalsAndGaps(unittest.TestCase):
    def test_total_duration_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(9, 12), iv(11, 13)]), timedelta(hours=4))
        self.assertEqual(total_duration([]), timedelta(0))

    def test_find_gaps(self) -> None:
        self.assertEqual(find_gaps([iv(14, 15), iv(9, 10), iv(10, 12)]), [iv(12, 14)])
        self.assertEqual(find_gaps([iv(9, 10)]), [])
        self.assertEqual(find_gaps([]), [])


class TestIntersectIntervals(unittest.TestCase):
    def test_overlaps(self) -> None:
        left = [iv(9, 12), iv(14, 18)]
        right = [iv(11, 15), iv(17, 20)]
        self.assertEqual(intersect_intervals(left, right), [iv(11, 12), iv(14, 15), iv(17, 18)])
        self.assertEqual(intersect_intervals(right, left), intersect_intervals(left, right))

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(10, 11)]), [])

    def test_containment_and_unmerged_input(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 17)], [iv(10, 11), iv(10, 12)]), [iv(10, 12)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(9, 10)]), [])
        self.assertEqual(intersect_intervals([iv(9, 10)], []), [])

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(ValueError):
            intersect_intervals([iv(9, 10)], [("bad", "2026-12-30T10:00:00Z")])


class TestSubtractIntervals(unittest.TestCase):
    def test_removes_middle_and_edges(self) -> None:
        base = [iv(9, 17)]
        removed = [iv(8, 10), iv(12, 13), iv(16, 18)]
        self.assertEqual(subtract_intervals(base, removed), [iv(10, 12), iv(13, 16)])

    def test_cut_spanning_several_base_intervals(self) -> None:
        base = [iv(9, 10), iv(11, 12), iv(13, 14)]
        self.assertEqual(subtract_intervals(base, [iv(9, 14)]), [])
        self.assertEqual(
            subtract_intervals(base, [Interval(ts(9, 30), ts(13, 30))]),
            [Interval(ts(9), ts(9, 30)), Interval(ts(13, 30), ts(14))],
        )

    def test_touching_cut_leaves_base_intact(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(10, 11), iv(8, 9)]), [iv(9, 10)])

    def test_full_removal_and_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(9, 10)]), [])
        self.assertEqual(subtract_intervals([], [iv(9, 10)]), [])
        self.assertEqual(subtract_intervals([iv(10, 12), iv(9, 10)], []), [iv(9, 12)])

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(ValueError):
            subtract_intervals([rec("09:00", "08:00")], [])


if __name__ == "__main__":
    unittest.main()
