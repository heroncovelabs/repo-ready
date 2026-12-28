import unittest
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_035 import (
    WindowBucket,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

T0 = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def sample(seconds: float, value: float) -> dict[str, object]:
    return {"timestamp": at(seconds), "value": value}


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(percentile(values, 50), 10.0)
        self.assertEqual(percentile(values, 95), 19.0)
        self.assertEqual(percentile(values, 100), 20.0)

    def test_unsorted_and_single_value(self) -> None:
        self.assertEqual(percentile([3.0, 1.0, 2.0], 50), 2.0)
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)
        for bad in (0, -1, 100.5, True, "50"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percentile([1.0], bad)  # type: ignore[arg-type]


class TestRollupTumbling(unittest.TestCase):
    def test_groups_and_summarizes(self) -> None:
        records = [sample(0, 1), sample(10, 3), sample(59, 2), sample(60, 10)]
        buckets = rollup_tumbling(records, width_s=60)
        self.assertEqual(len(buckets), 2)
        first, second = buckets
        self.assertEqual(
            first,
            WindowBucket(
                start=T0,
                end=at(60),
                count=3,
                total=6.0,
                minimum=1.0,
                maximum=3.0,
                mean=2.0,
                p50=2.0,
                p95=3.0,
            ),
        )
        self.assertEqual((second.start, second.count, second.p50, second.p95), (at(60), 1, 10.0, 10.0))

    def test_fills_missing_buckets(self) -> None:
        buckets = rollup_tumbling([sample(5, 1), sample(185, 2)], width_s=60)
        self.assertEqual([b.start for b in buckets], [T0, at(60), at(120), at(180)])
        self.assertEqual([b.count for b in buckets], [1, 0, 0, 1])
        gap = buckets[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)
        self.assertFalse(buckets[0].is_gap)

    def test_aligns_to_epoch_by_default(self) -> None:
        (bucket,) = rollup_tumbling([sample(90, 1)], width_s=3600)
        self.assertEqual(bucket.start, T0)
        self.assertEqual(bucket.end, at(3600))

    def test_custom_origin(self) -> None:
        (bucket,) = rollup_tumbling([sample(90, 1)], width_s=60, origin=at(30))
        self.assertEqual((bucket.start, bucket.end), (at(90), at(150)))

    def test_bucket_boundaries_are_half_open(self) -> None:
        buckets = rollup_tumbling([sample(0, 1), sample(59.999, 2), sample(60, 3)], width_s=60)
        self.assertEqual([b.count for b in buckets], [2, 1])

    def test_order_independent_of_input_order(self) -> None:
        records = [sample(s, v) for s, v in ((300, 4), (0, 1), (120, 2), (60, 9), (125, 5))]
        forward = rollup_tumbling(records, width_s=60)
        backward = rollup_tumbling(list(reversed(records)), width_s=60)
        self.assertEqual(forward, backward)
        self.assertEqual([b.start for b in forward], sorted(b.start for b in forward))

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(rollup_tumbling([], width_s=60), [])
        records = (sample(s, 1) for s in (0, 61))
        self.assertEqual([b.count for b in rollup_tumbling(records, width_s=60)], [1, 1])

    def test_accepts_epoch_seconds_and_non_utc_datetimes(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        records = [
            {"timestamp": T0.timestamp(), "value": 1},
            {"timestamp": int(T0.timestamp()) + 30, "value": 2},
            {"timestamp": at(45).astimezone(plus_two), "value": 3.5},
        ]
        (bucket,) = rollup_tumbling(records, width_s=60)
        self.assertEqual(bucket.start, T0)
        self.assertEqual(bucket.start.tzinfo, UTC)
        self.assertEqual(bucket.count, 3)
        self.assertEqual(bucket.total, 6.5)

    def test_negative_and_zero_values(self) -> None:
        (bucket,) = rollup_tumbling([sample(0, -5), sample(1, 0), sample(2, 5)], width_s=60)
        self.assertEqual((bucket.minimum, bucket.maximum, bucket.mean, bucket.p50), (-5.0, 5.0, 0.0, 0.0))

    def test_p95_over_many_samples(self) -> None:
        records = [sample(i % 60, float(v)) for i, v in enumerate(range(100, 0, -1))]
        (bucket,) = rollup_tumbling(records, width_s=60)
        self.assertEqual(bucket.count, 100)
        self.assertEqual(bucket.p50, 50.0)
        self.assertEqual(bucket.p95, 95.0)

    def test_too_many_buckets_raises(self) -> None:
        with self.assertRaises(ValueError):
            rollup_tumbling([sample(0, 1), sample(600, 1)], width_s=60, max_buckets=10)
        self.assertEqual(len(rollup_tumbling([sample(0, 1), sample(599, 1)], width_s=60, max_buckets=10)), 10)

    def test_invalid_width_raises(self) -> None:
        for bad in (0, -60, 1.5, True, "60", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rollup_tumbling([sample(0, 1)], width_s=bad)  # type: ignore[arg-type]

    def test_invalid_origin_and_max_buckets_raise(self) -> None:
        with self.assertRaises(ValueError):
            rollup_tumbling([], width_s=60, origin=datetime(2026, 1, 1))
        for bad in (0, -1, True, 2.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rollup_tumbling([], width_s=60, max_buckets=bad)  # type: ignore[arg-type]

    def test_malformed_records_raise(self) -> None:
        for record in (
            "not a mapping",
            {"value": 1},
            {"timestamp": T0},
            {"timestamp": datetime(2026, 12, 19), "value": 1},
            {"timestamp": "2026-12-19T12:00:00Z", "value": 1},
            {"timestamp": True, "value": 1},
            {"timestamp": float("nan"), "value": 1},
            {"timestamp": 1e20, "value": 1},
            {"timestamp": T0, "value": "1"},
            {"timestamp": T0, "value": None},
            {"timestamp": T0, "value": False},
            {"timestamp": T0, "value": float("inf")},
            {"timestamp": T0, "value": float("nan")},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                rollup_tumbling([sample(0, 1), record], width_s=60)  # type: ignore[list-item]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            rollup_tumbling([sample(0, 1), {"timestamp": T0, "value": "x"}], width_s=60)

    def test_width_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            rollup_tumbling([], 60)  # type: ignore[misc]

    def test_bucket_is_frozen(self) -> None:
        (bucket,) = rollup_tumbling([sample(0, 1)], width_s=60)
        with self.assertRaises(FrozenInstanceError):
            bucket.count = 2  # type: ignore[misc]


class TestRollupFixed(unittest.TestCase):
    def test_covers_exact_range_with_gaps(self) -> None:
        buckets = rollup_fixed([sample(70, 4), sample(80, 2)], width_s=60, start=T0, end=at(240))
        self.assertEqual([b.start for b in buckets], [T0, at(60), at(120), at(180)])
        self.assertEqual(buckets[-1].end, at(240))
        self.assertEqual([b.count for b in buckets], [0, 2, 0, 0])
        self.assertEqual((buckets[1].mean, buckets[1].p50, buckets[1].p95), (3.0, 2.0, 4.0))

    def test_ignores_samples_outside_range(self) -> None:
        records = [sample(-1, 100), sample(0, 1), sample(119.5, 2), sample(120, 100)]
        buckets = rollup_fixed(records, width_s=60, start=T0, end=at(120))
        self.assertEqual([b.count for b in buckets], [1, 1])
        self.assertEqual([b.maximum for b in buckets], [1.0, 2.0])

    def test_aligns_to_start_not_epoch(self) -> None:
        buckets = rollup_fixed([sample(100, 1)], width_s=60, start=at(30), end=at(150))
        self.assertEqual([(b.start, b.count) for b in buckets], [(at(30), 0), (at(90), 1)])

    def test_empty_input_is_all_gaps(self) -> None:
        buckets = rollup_fixed([], width_s=3600, start=T0, end=at(3 * 3600))
        self.assertEqual(len(buckets), 3)
        self.assertTrue(all(b.is_gap for b in buckets))

    def test_single_bucket_range(self) -> None:
        (bucket,) = rollup_fixed([sample(1, 1)], width_s=60, start=T0, end=at(60))
        self.assertEqual(bucket.count, 1)

    def test_non_utc_bounds_are_normalized(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        buckets = rollup_fixed(
            [sample(0, 1)], width_s=60, start=T0.astimezone(minus_five), end=at(60).astimezone(minus_five)
        )
        self.assertEqual(buckets[0].start, T0)
        self.assertEqual(buckets[0].start.tzinfo, UTC)

    def test_invalid_range_raises(self) -> None:
        for start, end in ((T0, T0), (at(60), T0), (T0, at(90))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], width_s=60, start=start, end=end)

    def test_naive_or_non_datetime_bounds_raise(self) -> None:
        naive = datetime(2026, 12, 19, 12, 0)
        for start, end in ((naive, at(60)), (T0, naive + timedelta(minutes=1)), (0, at(60))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], width_s=60, start=start, end=end)  # type: ignore[arg-type]

    def test_too_many_buckets_raises(self) -> None:
        with self.assertRaises(ValueError):
            rollup_fixed([], width_s=1, start=T0, end=at(11), max_buckets=10)

    def test_malformed_record_inside_or_outside_range_raises(self) -> None:
        for record in ({"timestamp": at(-3600), "value": "x"}, {"timestamp": T0}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                rollup_fixed([record], width_s=60, start=T0, end=at(60))

    def test_deterministic(self) -> None:
        records = [sample(s, s % 7) for s in range(0, 600, 13)]
        first = rollup_fixed(records, width_s=120, start=T0, end=at(600))
        second = rollup_fixed(records[::-1], width_s=120, start=T0, end=at(600))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
