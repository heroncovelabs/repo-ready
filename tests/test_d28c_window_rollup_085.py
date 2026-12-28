import dataclasses
import math
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_085 import (
    MAX_BUCKETS,
    RollupReport,
    WindowBucket,
    fixed_rollup,
    percentile,
    tumbling_rollup,
)

UTC = timezone.utc
T0 = 1_700_000_040  # 2023-11-14T22:14:00Z, a multiple of 60


def rec(ts: object, value: object) -> dict:
    return {"timestamp": ts, "value": value}


def utc(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, tz=UTC)


class TestPercentile(unittest.TestCase):
    def test_interpolates(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 50), 2.5)
        self.assertAlmostEqual(percentile(values, 95), 3.85)
        self.assertEqual(percentile(values, 100), 4.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)
        for q in (-1, 101, True, "50", math.nan):
            with self.subTest(q=q), self.assertRaises(ValueError):
                percentile([1.0], q)  # type: ignore[arg-type]


class TestTumblingRollup(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            rec(T0 + 5, 10),
            rec(T0 + 59, 30),
            rec(T0 + 30, 20),
            rec(T0 + 180, 4.5),  # two empty minutes in between
        ]
        self.report = tumbling_rollup(self.records, width_s=60)

    def test_report_shape(self) -> None:
        self.assertIsInstance(self.report, RollupReport)
        self.assertTrue(all(isinstance(b, WindowBucket) for b in self.report.buckets))
        self.assertEqual(self.report.width_s, 60)
        self.assertEqual(self.report.sample_count, 4)
        self.assertEqual(self.report.dropped, 0)
        self.assertEqual(self.report.filled_count, 2)

    def test_buckets_aligned_and_gap_filled(self) -> None:
        starts = [b.start for b in self.report.buckets]
        self.assertEqual(starts, [utc(T0 + 60 * i) for i in range(4)])
        self.assertTrue(all(b.end - b.start == timedelta(seconds=60) for b in self.report.buckets))
        self.assertTrue(all(b.start.tzinfo == UTC for b in self.report.buckets))
        self.assertEqual([b.filled for b in self.report.buckets], [False, True, True, False])

    def test_bucket_statistics(self) -> None:
        first = self.report.buckets[0]
        self.assertEqual(first.count, 3)
        self.assertEqual(first.total, 60.0)
        self.assertEqual(first.minimum, 10.0)
        self.assertEqual(first.maximum, 30.0)
        self.assertEqual(first.mean, 20.0)
        self.assertEqual(first.p50, 20.0)
        self.assertAlmostEqual(first.p95, 29.0)
        last = self.report.buckets[-1]
        self.assertEqual((last.count, last.p50, last.p95), (1, 4.5, 4.5))

    def test_empty_bucket_values(self) -> None:
        gap = self.report.buckets[1]
        self.assertEqual((gap.count, gap.total), (0, 0.0))
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)

    def test_order_independent(self) -> None:
        self.assertEqual(tumbling_rollup(list(reversed(self.records)), width_s=60), self.report)

    def test_boundary_belongs_to_next_bucket(self) -> None:
        report = tumbling_rollup([rec(T0 + 59.999, 1), rec(T0 + 60, 2)], width_s=60)
        self.assertEqual([b.count for b in report.buckets], [1, 1])
        self.assertEqual(report.buckets[1].start, utc(T0 + 60))

    def test_datetime_timestamps_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        aware = utc(T0 + 10).astimezone(plus_two)
        report = tumbling_rollup([rec(aware, 1), rec(T0 + 20, 3)], width_s=60)
        self.assertEqual(len(report.buckets), 1)
        self.assertEqual(report.buckets[0].start, utc(T0))
        self.assertEqual(report.buckets[0].mean, 2.0)

    def test_negative_epoch_floors(self) -> None:
        report = tumbling_rollup([rec(-1, 1)], width_s=60)
        self.assertEqual(report.buckets[0].start, utc(-60))

    def test_empty_input(self) -> None:
        self.assertEqual(tumbling_rollup([], width_s=60), RollupReport((), 60, 0, 0, 0))
        self.assertEqual(tumbling_rollup([], width_s=60, start=T0).buckets, ())

    def test_empty_input_with_bounds_fills_span(self) -> None:
        report = tumbling_rollup([], width_s=60, start=T0, end=T0 + 180)
        self.assertEqual(len(report.buckets), 3)
        self.assertEqual(report.filled_count, 3)
        self.assertEqual(report.sample_count, 0)

    def test_bounds_snap_and_drop(self) -> None:
        report = tumbling_rollup(
            self.records, width_s=60, start=utc(T0 + 70), end=utc(T0 + 121)
        )
        self.assertEqual([b.start for b in report.buckets], [utc(T0 + 60), utc(T0 + 120)])
        self.assertEqual(report.dropped, 4)
        self.assertEqual(report.sample_count, 0)

    def test_single_bound_excluding_all_samples(self) -> None:
        report = tumbling_rollup([rec(T0, 1)], width_s=60, start=T0 + 600)
        self.assertEqual(report.buckets, ())
        self.assertEqual(report.dropped, 1)

    def test_report_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.report.width_s = 1  # type: ignore[misc]


class TestFixedRollup(unittest.TestCase):
    def test_anchored_at_start(self) -> None:
        start = T0 + 15
        records = [rec(start - 1, 99), rec(start, 1), rec(start + 31, 2), rec(start + 90, 3)]
        report = fixed_rollup(records, start=start, end=start + 90, width_s=30)
        self.assertEqual([b.start for b in report.buckets], [utc(start + 30 * i) for i in range(3)])
        self.assertEqual([b.count for b in report.buckets], [1, 1, 0])
        self.assertEqual(report.dropped, 2)
        self.assertEqual(report.sample_count, 2)
        self.assertEqual(report.filled_count, 1)

    def test_datetime_bounds(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        report = fixed_rollup(
            [rec(start + timedelta(hours=1, minutes=5), 8)],
            start=start,
            end=start + timedelta(hours=3),
            width_s=3600,
        )
        self.assertEqual([b.count for b in report.buckets], [0, 1, 0])
        self.assertEqual(report.buckets[-1].end, start + timedelta(hours=3))

    def test_empty_input_fills_every_bucket(self) -> None:
        report = fixed_rollup([], start=T0, end=T0 + 120, width_s=60)
        self.assertEqual(len(report.buckets), 2)
        self.assertTrue(all(b.filled for b in report.buckets))

    def test_percentiles(self) -> None:
        records = [rec(T0 + i % 60, float(i)) for i in range(1, 21)]
        bucket = fixed_rollup(records, start=T0, end=T0 + 60, width_s=60).buckets[0]
        self.assertEqual(bucket.p50, 10.5)
        self.assertAlmostEqual(bucket.p95, 19.05)

    def test_range_must_divide_evenly(self) -> None:
        with self.assertRaises(ValueError):
            fixed_rollup([], start=T0, end=T0 + 90, width_s=60)

    def test_end_must_follow_start(self) -> None:
        for end in (T0, T0 - 60):
            with self.subTest(end=end), self.assertRaises(ValueError):
                fixed_rollup([], start=T0, end=end, width_s=60)


class TestInvalidInput(unittest.TestCase):
    def test_bad_width(self) -> None:
        for width in (0, -60, 1.5, True, "60", None):
            with self.subTest(width=width), self.assertRaises(ValueError):
                tumbling_rollup([], width_s=width)  # type: ignore[arg-type]
            with self.subTest(width=width), self.assertRaises(ValueError):
                fixed_rollup([], start=T0, end=T0 + 60, width_s=width)  # type: ignore[arg-type]

    def test_records_not_a_sequence(self) -> None:
        for records in ("abc", b"abc", None, {"timestamp": T0, "value": 1}, 5):
            with self.subTest(records=records), self.assertRaises(ValueError):
                tumbling_rollup(records, width_s=60)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        bad = [
            "not-a-mapping",
            {"value": 1},
            {"timestamp": T0},
            rec(None, 1),
            rec("2024-01-01", 1),
            rec(True, 1),
            rec(math.nan, 1),
            rec(math.inf, 1),
            rec(datetime(2024, 1, 1), 1),
            rec(T0, None),
            rec(T0, "1"),
            rec(T0, False),
            rec(T0, math.nan),
            rec(T0, -math.inf),
        ]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "record 1"):
                    tumbling_rollup([rec(T0, 1), record], width_s=60)

    def test_error_does_not_echo_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(ValueError) as ctx:
            tumbling_rollup([rec(T0, secret)], width_s=60)
        self.assertNotIn(secret, str(ctx.exception))

    def test_bad_bounds(self) -> None:
        for bound in (datetime(2024, 1, 1), "now", math.inf, False):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                tumbling_rollup([], width_s=60, start=bound)  # type: ignore[arg-type]
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                fixed_rollup([], start=bound, end=T0, width_s=60)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tumbling_rollup([], width_s=60, start=T0, end=T0)

    def test_span_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "buckets"):
            tumbling_rollup([rec(0, 1), rec(MAX_BUCKETS, 1)], width_s=1)
        report = tumbling_rollup([rec(0, 1), rec(MAX_BUCKETS - 1, 1)], width_s=1)
        self.assertEqual(len(report.buckets), MAX_BUCKETS)


if __name__ == "__main__":
    unittest.main()
