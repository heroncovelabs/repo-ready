import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_195 import (
    WindowBucket,
    nearest_rank_percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc


def at(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 12, 19, 10, minute, second, tzinfo=UTC)


def rec(timestamp: object, value: object) -> dict[str, object]:
    return {"timestamp": timestamp, "value": value}


class TestNearestRankPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(nearest_rank_percentile(values, 50), 10.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 19.0)
        self.assertEqual(nearest_rank_percentile(values, 100), 20.0)
        self.assertEqual(nearest_rank_percentile([3.0, 1.0, 2.0], 50), 2.0)

    def test_single_value(self) -> None:
        self.assertEqual(nearest_rank_percentile([7.5], 50), 7.5)
        self.assertEqual(nearest_rank_percentile([7.5], 95), 7.5)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            nearest_rank_percentile([], 50)
        for bad in (0, -1, 100.5, True, "50"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                nearest_rank_percentile([1.0], bad)  # type: ignore[arg-type]


class TestRollupTumbling(unittest.TestCase):
    def test_buckets_and_statistics(self) -> None:
        records = [
            rec(at(0, 5), 4),
            rec(at(0, 30), 1),
            rec(at(0, 59), 3.5),
            rec(at(1, 0), 10),
        ]
        first, second = rollup_tumbling(records, width_seconds=60)
        self.assertEqual(
            first,
            WindowBucket(
                start=at(0),
                end=at(1),
                count=3,
                total=8.5,
                minimum=1.0,
                maximum=4.0,
                mean=8.5 / 3,
                p50=3.5,
                p95=4.0,
            ),
        )
        self.assertEqual((second.start, second.count, second.p50, second.p95), (at(1), 1, 10.0, 10.0))

    def test_fills_missing_buckets(self) -> None:
        records = [rec(at(0), 1), rec(at(3, 10), 2)]
        buckets = rollup_tumbling(records, width_seconds=60)
        self.assertEqual([b.start for b in buckets], [at(0), at(1), at(2), at(3)])
        self.assertEqual([b.count for b in buckets], [1, 0, 0, 1])
        gap = buckets[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)
        self.assertFalse(buckets[0].is_gap)

    def test_fill_gaps_disabled(self) -> None:
        records = [rec(at(0), 1), rec(at(3, 10), 2)]
        buckets = rollup_tumbling(records, width_seconds=60, fill_gaps=False)
        self.assertEqual([b.start for b in buckets], [at(0), at(3)])

    def test_windows_are_epoch_aligned(self) -> None:
        (bucket,) = rollup_tumbling([rec(at(7, 30), 1)], width_seconds=300)
        self.assertEqual((bucket.start, bucket.end), (at(5), at(10)))

    def test_boundary_belongs_to_next_window(self) -> None:
        records = [rec(at(0, 59) + timedelta(microseconds=999_999), 1), rec(at(1), 2)]
        buckets = rollup_tumbling(records, width_seconds=60)
        self.assertEqual([(b.start, b.count) for b in buckets], [(at(0), 1), (at(1), 1)])

    def test_empty_input_and_generator_input(self) -> None:
        self.assertEqual(rollup_tumbling([], width_seconds=60), [])
        records = (rec(at(m), m) for m in (2, 0))
        self.assertEqual([b.count for b in rollup_tumbling(records, width_seconds=60)], [1, 0, 1])

    def test_order_independent(self) -> None:
        records = [rec(at(0, s), v) for s, v in ((1, 0.1), (2, 0.2), (3, 0.3), (59, 5)) for _ in range(3)]
        forward = rollup_tumbling(records, width_seconds=60)
        backward = rollup_tumbling(list(reversed(records)), width_seconds=60)
        self.assertEqual(forward, backward)

    def test_accepts_timestamp_formats(self) -> None:
        epoch = at(0).timestamp()
        records = [
            rec(at(0, 1), 1),
            rec("2026-12-19T10:00:02Z", 2),
            rec("2026-12-19T12:00:03+02:00", 3),
            rec(int(epoch) + 4, 4),
            rec(epoch + 5.5, 5),
            rec(datetime(2026, 12, 19, 5, 0, 6, tzinfo=timezone(timedelta(hours=-5))), 6),
        ]
        (bucket,) = rollup_tumbling(records, width_seconds=60)
        self.assertEqual(bucket.count, 6)
        self.assertEqual(bucket.start, at(0))
        self.assertEqual(bucket.start.tzinfo, UTC)

    def test_pre_epoch_timestamps(self) -> None:
        buckets = rollup_tumbling([rec(-1, 1), rec(0, 2)], width_seconds=60)
        self.assertEqual(
            [b.start for b in buckets],
            [datetime(1969, 12, 31, 23, 59, tzinfo=UTC), datetime(1970, 1, 1, tzinfo=UTC)],
        )

    def test_p95_with_many_samples(self) -> None:
        records = [rec(at(0, s % 60), s) for s in range(1, 101)]
        (bucket,) = rollup_tumbling(records, width_seconds=60)
        self.assertEqual((bucket.p50, bucket.p95, bucket.mean, bucket.total), (50.0, 95.0, 50.5, 5050.0))

    def test_keyword_only_arguments(self) -> None:
        with self.assertRaises(TypeError):
            rollup_tumbling([], 60)  # type: ignore[misc]

    def test_bucket_is_frozen(self) -> None:
        (bucket,) = rollup_tumbling([rec(at(0), 1)], width_seconds=60)
        with self.assertRaises(FrozenInstanceError):
            bucket.count = 2  # type: ignore[misc]

    def test_invalid_width_raises(self) -> None:
        for bad in (0, -60, 1.5, True, "60", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rollup_tumbling([], width_seconds=bad)  # type: ignore[arg-type]

    def test_malformed_records_raise(self) -> None:
        for record in (
            "not a mapping",
            None,
            {"value": 1},
            {"timestamp": at(0)},
            rec(datetime(2026, 12, 19, 10, 0), 1),
            rec("2026-12-19T10:00:00", 1),
            rec("yesterday", 1),
            rec("", 1),
            rec(True, 1),
            rec(None, 1),
            rec(float("nan"), 1),
            rec(10**20, 1),
            rec(at(0), "1"),
            rec(at(0), None),
            rec(at(0), False),
            rec(at(0), float("nan")),
            rec(at(0), float("inf")),
            rec(at(0), 10**400),
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                rollup_tumbling([record], width_seconds=60)  # type: ignore[list-item]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 value"):
            rollup_tumbling([rec(at(0), 1), rec(at(0), "x")], width_seconds=60)


class TestRollupFixed(unittest.TestCase):
    def test_emits_every_window_in_range(self) -> None:
        records = [rec(at(1, 30), 5), rec(at(1, 45), 7)]
        buckets = rollup_fixed(records, start=at(0), end=at(4), width_seconds=60)
        self.assertEqual([b.start for b in buckets], [at(0), at(1), at(2), at(3)])
        self.assertEqual(buckets[-1].end, at(4))
        self.assertEqual([b.count for b in buckets], [0, 2, 0, 0])
        self.assertEqual((buckets[1].p50, buckets[1].p95, buckets[1].mean), (5.0, 7.0, 6.0))

    def test_windows_anchor_at_start(self) -> None:
        records = [rec(at(0, 40), 1), rec(at(1, 29), 2), rec(at(1, 30), 3)]
        buckets = rollup_fixed(records, start=at(0, 30), end=at(2, 30), width_seconds=60)
        self.assertEqual([(b.start, b.count) for b in buckets], [(at(0, 30), 2), (at(1, 30), 1)])

    def test_samples_outside_range_are_ignored(self) -> None:
        records = [rec(at(0) - timedelta(microseconds=1), 1), rec(at(0), 2), rec(at(2), 3)]
        buckets = rollup_fixed(records, start=at(0), end=at(2), width_seconds=60)
        self.assertEqual([b.count for b in buckets], [1, 0])
        self.assertEqual(buckets[0].total, 2.0)

    def test_empty_input(self) -> None:
        buckets = rollup_fixed([], start=at(0), end=at(2), width_seconds=60)
        self.assertEqual(len(buckets), 2)
        self.assertTrue(all(b.is_gap for b in buckets))
        self.assertEqual(rollup_fixed([], start=at(0), end=at(2), width_seconds=60, fill_gaps=False), [])

    def test_fill_gaps_disabled(self) -> None:
        records = [rec(at(2), 1)]
        buckets = rollup_fixed(records, start=at(0), end=at(4), width_seconds=60, fill_gaps=False)
        self.assertEqual([b.start for b in buckets], [at(2)])

    def test_single_window_range(self) -> None:
        (bucket,) = rollup_fixed([rec(at(0), 1)], start=at(0), end=at(1), width_seconds=60)
        self.assertEqual((bucket.start, bucket.end, bucket.count), (at(0), at(1), 1))

    def test_range_accepts_strings_and_epoch(self) -> None:
        buckets = rollup_fixed(
            [rec(at(0), 1)],
            start="2026-12-19T11:00:00+01:00",
            end=at(1).timestamp(),
            width_seconds=30,
        )
        self.assertEqual([b.start for b in buckets], [at(0), at(0, 30)])

    def test_invalid_range_raises(self) -> None:
        for start, end in (
            (at(1), at(1)),
            (at(2), at(1)),
            (at(0), at(1, 30)),
            (datetime(2026, 12, 19, 10, 0), at(1)),
            ("bogus", at(1)),
            (at(0), None),
        ):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], start=start, end=end, width_seconds=60)  # type: ignore[arg-type]

    def test_invalid_width_raises(self) -> None:
        with self.assertRaises(ValueError):
            rollup_fixed([], start=at(0), end=at(1), width_seconds=0)

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            rollup_fixed([rec(at(0), "bad")], start=at(0), end=at(1), width_seconds=60)

    def test_deterministic(self) -> None:
        records = [rec(at(m, s), m * s) for m in range(3) for s in (5, 25, 45)]
        first = rollup_fixed(records, start=at(0), end=at(3), width_seconds=60)
        second = rollup_fixed(records[::-1], start=at(0), end=at(3), width_seconds=60)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
