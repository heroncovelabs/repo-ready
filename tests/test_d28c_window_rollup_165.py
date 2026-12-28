import dataclasses
import math
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_165 import (
    RollupReport,
    WindowBucket,
    fixed_rollup,
    tumbling_rollup,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)
EPOCH0 = int(T0.timestamp())


def rec(ts: object, value: object) -> dict:
    return {"ts": ts, "value": value}


class TestTumblingRollup(unittest.TestCase):
    def test_buckets_are_epoch_aligned_and_summarised(self) -> None:
        records = [rec(EPOCH0 + offset, value) for offset, value in [(5, 1), (10, 2), (30, 3), (59, 4)]]
        report = tumbling_rollup(records, window_s=60)
        self.assertIsInstance(report, RollupReport)
        self.assertEqual(len(report.buckets), 1)
        bucket = report.buckets[0]
        self.assertIsInstance(bucket, WindowBucket)
        self.assertEqual(bucket.start, T0)
        self.assertEqual(bucket.end, T0 + timedelta(seconds=60))
        self.assertEqual(bucket.count, 4)
        self.assertEqual(bucket.total, 10.0)
        self.assertEqual(bucket.minimum, 1.0)
        self.assertEqual(bucket.maximum, 4.0)
        self.assertAlmostEqual(bucket.p50, 2.5)
        self.assertAlmostEqual(bucket.p95, 3.85)
        self.assertFalse(bucket.is_gap)
        self.assertEqual(report.sample_count, 4)
        self.assertEqual(report.window_s, 60)

    def test_window_start_is_inclusive_end_exclusive(self) -> None:
        report = tumbling_rollup([rec(EPOCH0, 1), rec(EPOCH0 + 60, 2)], window_s=60)
        self.assertEqual([b.count for b in report.buckets], [1, 1])
        self.assertEqual(report.buckets[1].start, T0 + timedelta(seconds=60))

    def test_missing_buckets_are_gap_filled(self) -> None:
        report = tumbling_rollup([rec(EPOCH0, 1), rec(EPOCH0 + 180, 2)], window_s=60)
        self.assertEqual([b.count for b in report.buckets], [1, 0, 0, 1])
        self.assertEqual(report.gap_count, 2)
        gap = report.buckets[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)
        starts = [b.start for b in report.buckets]
        self.assertEqual(starts, [T0 + timedelta(seconds=60 * i) for i in range(4)])

    def test_fill_gaps_false_keeps_only_populated_buckets(self) -> None:
        report = tumbling_rollup(
            [rec(EPOCH0 + 180, 2), rec(EPOCH0, 1)], window_s=60, fill_gaps=False
        )
        self.assertEqual([b.start for b in report.buckets], [T0, T0 + timedelta(seconds=180)])
        self.assertEqual(report.gap_count, 0)

    def test_output_is_independent_of_input_order(self) -> None:
        records = [rec(EPOCH0 + offset, offset % 7) for offset in range(0, 600, 13)]
        forward = tumbling_rollup(records, window_s=120)
        backward = tumbling_rollup(list(reversed(records)), window_s=120)
        self.assertEqual(forward, backward)

    def test_aware_datetimes_are_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        local = datetime(2026, 1, 1, 2, 0, 30, tzinfo=plus_two)
        report = tumbling_rollup([rec(local, 5), rec(EPOCH0 + 10, 7)], window_s=60)
        self.assertEqual(len(report.buckets), 1)
        self.assertEqual(report.buckets[0].count, 2)
        self.assertEqual(report.buckets[0].start.tzinfo, UTC)

    def test_single_sample_percentiles(self) -> None:
        bucket = tumbling_rollup([rec(EPOCH0, 4.5)], window_s=1).buckets[0]
        self.assertEqual((bucket.p50, bucket.p95), (4.5, 4.5))

    def test_float_timestamps_and_pre_epoch_values(self) -> None:
        report = tumbling_rollup([rec(-0.5, 1), rec(0.25, 2)], window_s=1)
        self.assertEqual(
            [b.start for b in report.buckets],
            [datetime(1969, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(1970, 1, 1, tzinfo=UTC)],
        )

    def test_empty_records(self) -> None:
        report = tumbling_rollup([], window_s=60)
        self.assertEqual(report.buckets, ())
        self.assertEqual((report.sample_count, report.skipped_records, report.gap_count), (0, 0, 0))

    def test_malformed_records_are_skipped_and_counted(self) -> None:
        records = [
            rec(EPOCH0, 1),
            "not a mapping",
            None,
            {"ts": EPOCH0},
            {"value": 1},
            rec(datetime(2026, 1, 1), 1),
            rec(True, 1),
            rec(EPOCH0, False),
            rec(EPOCH0, "1"),
            rec("2026-01-01", 1),
            rec(math.nan, 1),
            rec(EPOCH0, math.inf),
        ]
        report = tumbling_rollup(records, window_s=60)
        self.assertEqual(report.sample_count, 1)
        self.assertEqual(report.skipped_records, 11)
        self.assertEqual(len(report.buckets), 1)

    def test_only_malformed_records_yield_no_buckets(self) -> None:
        report = tumbling_rollup([{"ts": None}], window_s=60)
        self.assertEqual(report.buckets, ())
        self.assertEqual(report.skipped_records, 1)

    def test_max_buckets_guard(self) -> None:
        records = [rec(0, 1), rec(3600, 1)]
        with self.assertRaises(ValueError):
            tumbling_rollup(records, window_s=60, max_buckets=60)
        self.assertEqual(len(tumbling_rollup(records, window_s=60, max_buckets=61).buckets), 61)
        sparse = tumbling_rollup(records, window_s=60, fill_gaps=False, max_buckets=1)
        self.assertEqual(len(sparse.buckets), 2)

    def test_results_are_frozen(self) -> None:
        report = tumbling_rollup([rec(EPOCH0, 1)], window_s=60)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.window_s = 1  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.buckets[0].count = 2  # type: ignore[misc]


class TestFixedRollup(unittest.TestCase):
    def test_range_is_fully_gap_filled(self) -> None:
        report = fixed_rollup(
            [rec(EPOCH0 + 70, 3), rec(EPOCH0 + 75, 5)],
            start=T0,
            end=T0 + timedelta(minutes=4),
            window_s=60,
        )
        self.assertEqual([b.count for b in report.buckets], [0, 2, 0, 0])
        self.assertEqual(report.gap_count, 3)
        self.assertEqual(report.buckets[0].start, T0)
        self.assertEqual(report.buckets[-1].end, T0 + timedelta(minutes=4))
        self.assertAlmostEqual(report.buckets[1].p50, 4.0)
        self.assertAlmostEqual(report.buckets[1].p95, 4.9)

    def test_buckets_align_to_start_not_epoch(self) -> None:
        start = T0 + timedelta(seconds=30)
        report = fixed_rollup(
            [rec(EPOCH0 + 30, 1), rec(EPOCH0 + 89, 2), rec(EPOCH0 + 90, 3)],
            start=start,
            end=start + timedelta(minutes=2),
            window_s=60,
        )
        self.assertEqual([b.start for b in report.buckets], [start, start + timedelta(seconds=60)])
        self.assertEqual([b.count for b in report.buckets], [2, 1])

    def test_samples_outside_range_are_counted(self) -> None:
        records = [rec(EPOCH0 - 1, 1), rec(EPOCH0, 2), rec(EPOCH0 + 119, 3), rec(EPOCH0 + 120, 4)]
        report = fixed_rollup(records, start=T0, end=T0 + timedelta(minutes=2), window_s=60)
        self.assertEqual(report.sample_count, 2)
        self.assertEqual(report.out_of_range, 2)
        self.assertEqual([b.total for b in report.buckets], [2.0, 3.0])

    def test_empty_records_produce_all_gap_buckets(self) -> None:
        report = fixed_rollup([], start=T0, end=T0 + timedelta(hours=1), window_s=900)
        self.assertEqual(len(report.buckets), 4)
        self.assertTrue(all(b.is_gap for b in report.buckets))
        self.assertEqual(report.gap_count, 4)

    def test_fill_gaps_false(self) -> None:
        report = fixed_rollup(
            [rec(EPOCH0 + 1000, 1)],
            start=T0,
            end=T0 + timedelta(hours=1),
            window_s=900,
            fill_gaps=False,
        )
        self.assertEqual([b.start for b in report.buckets], [T0 + timedelta(seconds=900)])

    def test_single_window_range(self) -> None:
        report = fixed_rollup([rec(EPOCH0, 1)], start=T0, end=T0 + timedelta(seconds=1), window_s=1)
        self.assertEqual(len(report.buckets), 1)
        self.assertEqual(report.buckets[0].count, 1)

    def test_range_bounds_validation(self) -> None:
        with self.assertRaises(TypeError):
            fixed_rollup([], start=datetime(2026, 1, 1), end=T0, window_s=60)
        with self.assertRaises(TypeError):
            fixed_rollup([], start=T0, end=EPOCH0 + 60, window_s=60)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            fixed_rollup([], start=T0, end=T0, window_s=60)
        with self.assertRaises(ValueError):
            fixed_rollup([], start=T0 + timedelta(minutes=1), end=T0, window_s=60)
        with self.assertRaises(ValueError):
            fixed_rollup([], start=T0, end=T0 + timedelta(seconds=90), window_s=60)
        with self.assertRaises(ValueError):
            fixed_rollup([], start=T0, end=T0 + timedelta(hours=1), window_s=1, max_buckets=3599)


class TestParameterValidation(unittest.TestCase):
    def test_records_must_be_a_sequence(self) -> None:
        for bad in ("abc", b"abc", {"ts": 1}, None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                tumbling_rollup(bad, window_s=60)  # type: ignore[arg-type]

    def test_window_s(self) -> None:
        for bad in (True, 1.5, "60", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                tumbling_rollup([], window_s=bad)  # type: ignore[arg-type]
        for bad in (0, -60):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tumbling_rollup([], window_s=bad)

    def test_fill_gaps_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            tumbling_rollup([], window_s=60, fill_gaps=1)  # type: ignore[arg-type]

    def test_max_buckets(self) -> None:
        with self.assertRaises(TypeError):
            tumbling_rollup([], window_s=60, max_buckets=True)
        with self.assertRaises(TypeError):
            tumbling_rollup([], window_s=60, max_buckets=2.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tumbling_rollup([], window_s=60, max_buckets=0)


if __name__ == "__main__":
    unittest.main()
