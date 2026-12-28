import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_079 import (
    Interval,
    IntervalError,
    MergeResult,
    coerce_interval,
    intersect_intervals,
    merge_intervals,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 19, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(9, 11)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(8)  # type: ignore[misc]

    def test_normalises_offsets_and_strings_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        interval = Interval(datetime(2026, 12, 19, 11, tzinfo=plus_two), "2026-12-19T10:00:00Z")
        self.assertEqual(interval, iv(9, 10))
        self.assertIs(interval.start.tzinfo, UTC)

    def test_smallest_interval_is_one_microsecond(self) -> None:
        interval = Interval(at(9), at(9) + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_rejects_empty_and_inverted(self) -> None:
        with self.assertRaisesRegex(IntervalError, "before end"):
            Interval(at(9), at(9))
        with self.assertRaisesRegex(IntervalError, "before end"):
            Interval(at(10), at(9))

    def test_rejects_naive_and_bad_types(self) -> None:
        with self.assertRaisesRegex(IntervalError, "timezone-aware"):
            Interval(datetime(2026, 12, 19, 9), at(10))
        with self.assertRaisesRegex(IntervalError, "timezone-aware"):
            Interval(at(9), "2026-12-19T10:00:00")
        with self.assertRaisesRegex(IntervalError, "ISO 8601"):
            Interval("yesterday", at(10))
        with self.assertRaisesRegex(IntervalError, "got int"):
            Interval(at(9), 1766138400)  # type: ignore[arg-type]
        self.assertTrue(issubclass(IntervalError, ValueError))


class TestCoerceInterval(unittest.TestCase):
    def test_accepts_supported_records(self) -> None:
        expected = iv(9, 10)
        self.assertIs(coerce_interval(expected), expected)
        self.assertEqual(coerce_interval({"start": at(9), "end": at(10)}), expected)
        self.assertEqual(coerce_interval(("2026-12-19T09:00Z", "2026-12-19T10:00Z")), expected)
        self.assertEqual(coerce_interval([at(9), at(10)]), expected)

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaisesRegex(IntervalError, "missing end"):
            coerce_interval({"start": at(9)})
        with self.assertRaisesRegex(IntervalError, "missing start, end"):
            coerce_interval({})
        for record in [(at(9),), (at(9), at(10), at(11)), "09:00-10:00", None, 5]:
            with self.subTest(record=record), self.assertRaises(IntervalError):
                coerce_interval(record)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            merge_intervals([]),
            MergeResult(intervals=(), gaps=(), total=timedelta(), gap_total=timedelta()),
        )

    def test_merges_overlapping_touching_and_contained(self) -> None:
        result = merge_intervals([iv(13, 14), iv(9, 11), iv(10, 12), iv(12, 13), iv(9, 10)])
        self.assertEqual(result.intervals, (iv(9, 14),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(hours=5))

    def test_reports_exact_gaps(self) -> None:
        result = merge_intervals([iv(15, 16), iv(9, 10), Interval(at(11, 30), at(12))])
        self.assertEqual(result.intervals, (iv(9, 10), Interval(at(11, 30), at(12)), iv(15, 16)))
        self.assertEqual(result.gaps, (Interval(at(10), at(11, 30)), iv(12, 15)))
        self.assertEqual(result.total, timedelta(hours=2, minutes=30))
        self.assertEqual(result.gap_total, timedelta(hours=4, minutes=30))

    def test_one_microsecond_gap_is_kept(self) -> None:
        tick = timedelta(microseconds=1)
        result = merge_intervals([Interval(at(9), at(10)), Interval(at(10) + tick, at(11))])
        self.assertEqual(len(result.intervals), 2)
        self.assertEqual(result.gaps, (Interval(at(10), at(10) + tick),))

    def test_order_independent(self) -> None:
        records = [iv(14, 15), iv(9, 10), iv(9, 12), iv(11, 13)]
        expected = merge_intervals(records)
        self.assertEqual(merge_intervals(reversed(records)), expected)
        self.assertEqual(merge_intervals(iter(sorted(records))), expected)
        self.assertEqual(expected.intervals, (iv(9, 13), iv(14, 15)))

    def test_mixed_records(self) -> None:
        result = merge_intervals(
            [{"start": "2026-12-19T09:00:00+00:00", "end": "2026-12-19T10:00:00Z"}, (at(10), at(11))]
        )
        self.assertEqual(result.intervals, (iv(9, 11),))

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(IntervalError):
            merge_intervals([iv(9, 10), {"start": at(9)}])
        for records in [None, "2026-12-19", {"start": at(9), "end": at(10)}]:
            with self.subTest(records=records), self.assertRaises(IntervalError):
                merge_intervals(records)  # type: ignore[arg-type]


class TestTotalDuration(unittest.TestCase):
    def test_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([]), timedelta())
        self.assertEqual(total_duration([iv(9, 11), iv(10, 12), iv(14, 15)]), timedelta(hours=4))


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], [iv(9, 10)]), ())
        self.assertEqual(intersect_intervals([iv(9, 10)], []), ())

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(9, 10)], [iv(10, 11)]), ())

    def test_multiple_overlaps(self) -> None:
        left = [iv(9, 12), iv(14, 18)]
        right = [iv(8, 10), iv(11, 15), iv(16, 17)]
        expected = (iv(9, 10), iv(11, 12), iv(14, 15), iv(16, 17))
        self.assertEqual(intersect_intervals(left, right), expected)
        self.assertEqual(intersect_intervals(right, left), expected)

    def test_unmerged_inputs(self) -> None:
        self.assertEqual(intersect_intervals([iv(10, 12), iv(9, 11)], [iv(10, 11), iv(11, 13)]), (iv(10, 12),))


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(9, 10)]), ())
        self.assertEqual(subtract_intervals([iv(10, 12)], []), (iv(10, 12),))

    def test_removes_middle_and_edges(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(9, 17)], [iv(8, 10), iv(12, 13), iv(16, 18)]),
            (iv(10, 12), iv(13, 16)),
        )

    def test_full_cover_and_touching(self) -> None:
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(9, 10)]), ())
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(8, 11)]), ())
        self.assertEqual(subtract_intervals([iv(9, 10)], [iv(10, 11), iv(8, 9)]), (iv(9, 10),))

    def test_one_cut_spans_several_base_intervals(self) -> None:
        self.assertEqual(
            subtract_intervals([iv(9, 11), iv(12, 14), iv(15, 16)], [iv(10, 13)]),
            (iv(9, 10), iv(13, 14), iv(15, 16)),
        )

    def test_subtract_and_intersect_partition_base(self) -> None:
        base = [iv(8, 12), iv(13, 18)]
        other = [iv(9, 10), iv(11, 14), iv(17, 20)]
        kept = subtract_intervals(base, other)
        shared = intersect_intervals(base, other)
        self.assertEqual(merge_intervals([*kept, *shared]).intervals, merge_intervals(base).intervals)
        self.assertEqual(intersect_intervals(kept, shared), ())

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(IntervalError):
            subtract_intervals([iv(9, 10)], [("bad", at(10))])


if __name__ == "__main__":
    unittest.main()
