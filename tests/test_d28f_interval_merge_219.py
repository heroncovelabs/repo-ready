import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28f_interval_merge_219 import (
    Interval,
    MergeResult,
    intersect_intervals,
    merge_intervals,
    parse_interval,
    subtract_intervals,
    total_duration,
)

UTC = timezone.utc


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 28, hour, minute, tzinfo=UTC)


def iv(start: int, end: int) -> Interval:
    return Interval(at(start), at(end))


class TestInterval(unittest.TestCase):
    def test_duration_and_frozen(self) -> None:
        interval = iv(1, 3)
        self.assertEqual(interval.duration, timedelta(hours=2))
        with self.assertRaises(FrozenInstanceError):
            interval.start = at(0)  # type: ignore[misc]

    def test_normalizes_zero_offset_to_utc(self) -> None:
        zero = timezone(timedelta(0), "Z0")
        interval = Interval(datetime(2026, 1, 1, tzinfo=zero), datetime(2026, 1, 2, tzinfo=zero))
        self.assertIs(interval.start.tzinfo, UTC)
        self.assertIs(interval.end.tzinfo, UTC)

    def test_smallest_interval_is_one_microsecond(self) -> None:
        interval = Interval(at(1), at(1) + timedelta(microseconds=1))
        self.assertEqual(interval.duration, timedelta(microseconds=1))

    def test_invalid_intervals_raise(self) -> None:
        cases = (
            (at(2), at(1)),
            (at(1), at(1)),
            (datetime(2026, 1, 1), at(1)),
            (at(1), datetime(2026, 12, 29, tzinfo=timezone(timedelta(hours=1)))),
            ("2026-01-01T00:00:00Z", at(1)),
            (at(1), None),
        )
        for start, end in cases:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                Interval(start, end)  # type: ignore[arg-type]


class TestParseInterval(unittest.TestCase):
    def test_accepted_record_shapes(self) -> None:
        expected = iv(1, 2)
        for record in (
            expected,
            (at(1), at(2)),
            [at(1), at(2)],
            {"start": at(1), "end": at(2)},
            ("2026-12-28T01:00:00Z", "2026-12-28T02:00:00+00:00"),
            {"start": " 2026-12-28T01:00:00Z ", "end": "2026-12-28T02:00:00Z", "label": "x"},
        ):
            with self.subTest(record=record):
                self.assertEqual(parse_interval(record), expected)

    def test_malformed_records_raise(self) -> None:
        for record in (
            None,
            "2026-12-28T01:00:00Z",
            42,
            (at(1),),
            (at(1), at(2), at(3)),
            {"start": at(1)},
            {"end": at(2)},
            ("2026-12-28T01:00:00", "2026-12-28T02:00:00"),
            ("2026-12-28T01:00:00+02:00", "2026-12-28T05:00:00+02:00"),
            ("not a time", "2026-12-28T02:00:00Z"),
            ("2026-02-30T00:00:00Z", "2026-03-01T00:00:00Z"),
            (1_700_000_000, 1_700_000_060),
            (True, False),
            ("2026-12-28T02:00:00Z", "2026-12-28T01:00:00Z"),
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_interval(record)


class TestMergeIntervals(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            merge_intervals([]),
            MergeResult(intervals=(), gaps=(), total=timedelta(0), gap_total=timedelta(0)),
        )

    def test_single_interval(self) -> None:
        result = merge_intervals([(at(1), at(2))])
        self.assertEqual(result.intervals, (iv(1, 2),))
        self.assertEqual(result.gaps, ())
        self.assertEqual(result.total, timedelta(hours=1))

    def test_merges_overlaps_and_reports_gaps(self) -> None:
        result = merge_intervals([iv(5, 7), iv(1, 3), iv(2, 4), iv(9, 10), iv(6, 7)])
        self.assertEqual(result.intervals, (iv(1, 4), iv(5, 7), iv(9, 10)))
        self.assertEqual(result.gaps, (iv(4, 5), iv(7, 9)))
        self.assertEqual(result.total, timedelta(hours=6))
        self.assertEqual(result.gap_total, timedelta(hours=3))

    def test_touching_intervals_merge(self) -> None:
        result = merge_intervals([iv(2, 3), iv(1, 2)])
        self.assertEqual(result.intervals, (iv(1, 3),))
        self.assertEqual(result.gaps, ())

    def test_contained_and_duplicate_intervals(self) -> None:
        result = merge_intervals([iv(1, 10), iv(2, 3), iv(1, 10), iv(9, 10)])
        self.assertEqual(result.intervals, (iv(1, 10),))
        self.assertEqual(result.total, timedelta(hours=9))

    def test_exact_microsecond_gap(self) -> None:
        gap_start = at(2)
        result = merge_intervals(
            [(at(1), gap_start), (gap_start + timedelta(microseconds=1), at(3))]
        )
        self.assertEqual(len(result.intervals), 2)
        self.assertEqual(result.gaps, (Interval(gap_start, gap_start + timedelta(microseconds=1)),))
        self.assertEqual(result.gap_total, timedelta(microseconds=1))
        self.assertEqual(result.total, timedelta(hours=2) - timedelta(microseconds=1))

    def test_order_independent_and_accepts_generators(self) -> None:
        records = [iv(5, 6), iv(1, 2), iv(3, 4), iv(1, 3)]
        forward = merge_intervals(records)
        self.assertEqual(forward, merge_intervals(reversed(records)))
        self.assertEqual(forward, merge_intervals(r for r in records))

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^record 1: "):
            merge_intervals([iv(1, 2), {"start": at(3)}])

    def test_rejects_non_collection_records(self) -> None:
        for records in ("2026-12-28T01:00:00Z", b"", {"start": at(1), "end": at(2)}):
            with self.subTest(records=records), self.assertRaises(ValueError):
                merge_intervals(records)  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            merge_intervals([]).total = timedelta(1)  # type: ignore[misc]


class TestIntersectIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(intersect_intervals([], []), ())
        self.assertEqual(intersect_intervals([iv(1, 2)], []), ())
        self.assertEqual(intersect_intervals([], [iv(1, 2)]), ())

    def test_overlaps(self) -> None:
        left = [iv(1, 5), iv(8, 12)]
        right = [iv(3, 9), iv(10, 11), iv(13, 14)]
        self.assertEqual(intersect_intervals(left, right), (iv(3, 5), iv(8, 9), iv(10, 11)))
        self.assertEqual(intersect_intervals(right, left), (iv(3, 5), iv(8, 9), iv(10, 11)))

    def test_touching_intervals_do_not_intersect(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 2)], [iv(2, 3)]), ())

    def test_overlapping_inputs_are_merged_first(self) -> None:
        self.assertEqual(intersect_intervals([iv(1, 3), iv(2, 4)], [iv(0, 10)]), (iv(1, 4),))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            intersect_intervals([iv(1, 2)], [(at(3), at(2))])


class TestSubtractIntervals(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(subtract_intervals([], [iv(1, 2)]), ())
        self.assertEqual(subtract_intervals([iv(1, 2)], []), (iv(1, 2),))

    def test_punches_holes(self) -> None:
        result = subtract_intervals([iv(1, 10)], [iv(2, 3), iv(5, 7)])
        self.assertEqual(result, (iv(1, 2), iv(3, 5), iv(7, 10)))

    def test_trims_edges_and_spans_multiple_bases(self) -> None:
        result = subtract_intervals([iv(1, 4), iv(6, 9)], [iv(0, 2), iv(3, 7), iv(8, 12)])
        self.assertEqual(result, (iv(2, 3), iv(7, 8)))

    def test_full_removal(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 2), iv(3, 4)], [iv(0, 5)]), ())
        self.assertEqual(subtract_intervals([iv(1, 2)], [iv(1, 2)]), ())

    def test_touching_removal_leaves_base(self) -> None:
        self.assertEqual(subtract_intervals([iv(2, 3)], [iv(1, 2), iv(3, 4)]), (iv(2, 3),))

    def test_overlapping_base_is_merged(self) -> None:
        self.assertEqual(subtract_intervals([iv(1, 3), iv(2, 5)], [iv(3, 4)]), (iv(1, 3), iv(4, 5)))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            subtract_intervals([iv(1, 2)], [("bad", "2026-12-28T02:00:00Z")])


class TestTotalDuration(unittest.TestCase):
    def test_counts_overlap_once(self) -> None:
        self.assertEqual(total_duration([iv(1, 3), iv(2, 4), iv(6, 7)]), timedelta(hours=4))

    def test_empty(self) -> None:
        self.assertEqual(total_duration([]), timedelta(0))

    def test_spans_days(self) -> None:
        records = [("2026-12-31T23:00:00Z", "2027-01-01T01:00:00Z")]
        self.assertEqual(total_duration(records), timedelta(hours=2))


if __name__ == "__main__":
    unittest.main()
