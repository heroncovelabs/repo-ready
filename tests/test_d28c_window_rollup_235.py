import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_235 import (
    WindowBucket,
    parse_timestamp,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def rec(minutes: float, value: float) -> dict[str, object]:
    return {"timestamp": at(minutes), "value": value}


class TestParseTimestamp(unittest.TestCase):
    def test_accepts_supported_forms(self) -> None:
        expected = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
        for value in (
            expected,
            "2026-12-19T12:00:00Z",
            "2026-12-19T14:00:00+02:00",
            " 2026-12-19T12:00:00+00:00 ",
            expected.timestamp(),
            int(expected.timestamp()),
            datetime(2026, 12, 19, 7, 0, tzinfo=timezone(timedelta(hours=-5))),
        ):
            with self.subTest(value=value):
                parsed = parse_timestamp(value)
                self.assertEqual(parsed, expected)
                self.assertEqual(parsed.utcoffset(), timedelta(0))

    def test_rejects_invalid(self) -> None:
        for value in (
            datetime(2026, 12, 19, 12, 0),
            "2026-12-19T12:00:00",
            "",
            "yesterday",
            "2026-02-30T00:00:00Z",
            float("nan"),
            float("inf"),
            10**20,
            True,
            None,
            [2026, 12, 19],
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_timestamp(value)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(percentile(values, 0.5), 10.0)
        self.assertEqual(percentile(values, 0.95), 19.0)
        self.assertEqual(percentile(values, 1.0), 20.0)
        self.assertEqual(percentile([7.0], 0.5), 7.0)
        self.assertEqual(percentile([7.0], 0.95), 7.0)
        self.assertEqual(percentile([1.0, 2.0], 0.5), 1.0)
        self.assertEqual(percentile([1.0, 2.0], 0.95), 2.0)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 0.5)
        for fraction in (0, -0.1, 1.5):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                percentile([1.0], fraction)


class TestRollupTumbling(unittest.TestCase):
    def test_groups_and_summarises(self) -> None:
        records = [rec(0, 4), rec(1, 2), rec(4.99, 6), rec(5, 10)]
        buckets = rollup_tumbling(records, window_seconds=300)
        self.assertEqual(
            buckets,
            [
                WindowBucket(at(0), at(5), 3, 12.0, 2.0, 6.0, 4.0, 4.0, 6.0),
                WindowBucket(at(5), at(10), 1, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0),
            ],
        )

    def test_windows_are_epoch_aligned(self) -> None:
        (bucket,) = rollup_tumbling([rec(7, 1)], window_seconds=600)
        self.assertEqual((bucket.start, bucket.end), (at(0), at(10)))
        (bucket,) = rollup_tumbling([{"timestamp": 3599, "value": 1}], window_seconds=3600)
        self.assertEqual(bucket.start, datetime(1970, 1, 1, tzinfo=UTC))

    def test_boundary_belongs_to_next_window(self) -> None:
        buckets = rollup_tumbling([rec(9.99, 1), rec(10, 2)], window_seconds=600)
        self.assertEqual([(b.start, b.count) for b in buckets], [(at(0), 1), (at(10), 1)])

    def test_fills_missing_buckets(self) -> None:
        buckets = rollup_tumbling([rec(0, 1), rec(15, 3)], window_seconds=300)
        self.assertEqual([b.start for b in buckets], [at(0), at(5), at(10), at(15)])
        self.assertEqual([b.count for b in buckets], [1, 0, 0, 1])
        gap = buckets[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual(gap, WindowBucket(at(5), at(10), 0, 0.0, None, None, None, None, None))

    def test_without_gap_filling(self) -> None:
        buckets = rollup_tumbling([rec(15, 3), rec(0, 1)], window_seconds=300, fill_gaps=False)
        self.assertEqual([b.start for b in buckets], [at(0), at(15)])
        self.assertFalse(any(b.is_gap for b in buckets))

    def test_p50_and_p95(self) -> None:
        records = [rec(0, v) for v in range(100, 0, -1)]
        (bucket,) = rollup_tumbling(records, window_seconds=60)
        self.assertEqual((bucket.p50, bucket.p95), (50.0, 95.0))
        self.assertEqual((bucket.minimum, bucket.maximum, bucket.mean), (1.0, 100.0, 50.5))
        self.assertEqual(bucket.total, 5050.0)

    def test_order_independent(self) -> None:
        records = [rec(0, 3), rec(2, 1), rec(11, 5), rec(1, 2), rec(30, 0.5)]
        forward = rollup_tumbling(records, window_seconds=300)
        backward = rollup_tumbling(list(reversed(records)), window_seconds=300)
        self.assertEqual(forward, backward)
        self.assertEqual([b.start for b in forward], sorted(b.start for b in forward))

    def test_mixed_timestamp_forms_and_offsets(self) -> None:
        records = [
            {"timestamp": "2026-12-19T12:00:30Z", "value": 1},
            {"timestamp": "2026-12-19T14:00:45+02:00", "value": 2},
            {"timestamp": at(0.5).timestamp(), "value": 3},
        ]
        (bucket,) = rollup_tumbling(records, window_seconds=60)
        self.assertEqual((bucket.start, bucket.count, bucket.total), (at(0), 3, 6.0))
        self.assertEqual(bucket.start.tzinfo, UTC)

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(rollup_tumbling([], window_seconds=60), [])
        records = (rec(m, 1) for m in (0, 2))
        self.assertEqual([b.count for b in rollup_tumbling(records, window_seconds=60)], [1, 0, 1])

    def test_negative_and_zero_values(self) -> None:
        (bucket,) = rollup_tumbling([rec(0, -2), rec(0, 0), rec(0, 2)], window_seconds=60)
        self.assertEqual((bucket.minimum, bucket.p50, bucket.total, bucket.mean), (-2.0, 0.0, 0.0, 0.0))

    def test_arguments_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            rollup_tumbling([], 60)  # type: ignore[misc]

    def test_invalid_window_seconds(self) -> None:
        for bad in (0, -60, 1.5, "60", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rollup_tumbling([rec(0, 1)], window_seconds=bad)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for record in (
            "not a mapping",
            None,
            {"value": 1},
            {"timestamp": at(0)},
            {"timestamp": "noon", "value": 1},
            {"timestamp": datetime(2026, 12, 19), "value": 1},
            {"timestamp": at(0), "value": "1"},
            {"timestamp": at(0), "value": None},
            {"timestamp": at(0), "value": True},
            {"timestamp": at(0), "value": float("nan")},
            {"timestamp": at(0), "value": float("-inf")},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                rollup_tumbling([rec(0, 1), record], window_seconds=60)  # type: ignore[list-item]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            rollup_tumbling([rec(0, 1), {"timestamp": at(0)}], window_seconds=60)

    def test_bucket_is_frozen(self) -> None:
        (bucket,) = rollup_tumbling([rec(0, 1)], window_seconds=60)
        with self.assertRaises(FrozenInstanceError):
            bucket.count = 2  # type: ignore[misc]


class TestRollupFixed(unittest.TestCase):
    def test_covers_whole_range_with_gaps(self) -> None:
        buckets = rollup_fixed(
            [rec(12, 4), rec(13, 8)], start=at(0), end=at(20), window_seconds=300
        )
        self.assertEqual([b.start for b in buckets], [at(0), at(5), at(10), at(15)])
        self.assertEqual(buckets[-1].end, at(20))
        self.assertEqual([b.count for b in buckets], [0, 0, 2, 0])
        self.assertEqual((buckets[2].p50, buckets[2].p95, buckets[2].mean), (4.0, 8.0, 6.0))

    def test_anchored_at_start_not_epoch(self) -> None:
        buckets = rollup_fixed([rec(3, 1), rec(8, 2)], start=at(2), end=at(12), window_seconds=300)
        self.assertEqual([(b.start, b.count) for b in buckets], [(at(2), 1), (at(7), 1)])

    def test_range_bounds_are_half_open(self) -> None:
        records = [rec(-0.01, 1), rec(0, 2), rec(9.99, 3), rec(10, 4)]
        buckets = rollup_fixed(records, start=at(0), end=at(10), window_seconds=600)
        self.assertEqual([(b.count, b.total) for b in buckets], [(2, 5.0)])

    def test_empty_input_yields_all_gaps(self) -> None:
        buckets = rollup_fixed([], start="2026-12-19T12:00:00Z", end="2026-12-19T12:03:00Z", window_seconds=60)
        self.assertEqual([b.start for b in buckets], [at(0), at(1), at(2)])
        self.assertTrue(all(b.is_gap for b in buckets))

    def test_single_window(self) -> None:
        (bucket,) = rollup_fixed([rec(0, 1)], start=at(0), end=at(1), window_seconds=60)
        self.assertEqual((bucket.start, bucket.end, bucket.count), (at(0), at(1), 1))

    def test_order_independent(self) -> None:
        records = [rec(4, 1), rec(0, 9), rec(2, 5), rec(4, 3)]
        forward = rollup_fixed(records, start=at(0), end=at(6), window_seconds=120)
        backward = rollup_fixed(records[::-1], start=at(0), end=at(6), window_seconds=120)
        self.assertEqual(forward, backward)

    def test_invalid_range(self) -> None:
        for start, end in ((at(10), at(0)), (at(0), at(0)), (at(0), at(7))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], start=start, end=end, window_seconds=300)

    def test_invalid_bounds(self) -> None:
        for start, end in ((None, at(5)), (at(0), "later"), (datetime(2026, 12, 19), at(5))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], start=start, end=end, window_seconds=300)

    def test_invalid_window_seconds(self) -> None:
        for bad in (0, -1, 2.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rollup_fixed([], start=at(0), end=at(5), window_seconds=bad)  # type: ignore[arg-type]

    def test_malformed_record_outside_range_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_fixed([{"timestamp": at(60), "value": "x"}], start=at(0), end=at(5), window_seconds=300)


if __name__ == "__main__":
    unittest.main()
