import math
import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_095 import (
    EPOCH,
    WindowBucket,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
BASE = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return BASE + timedelta(seconds=seconds)


def rec(seconds: float, value: float) -> dict[str, object]:
    return {"timestamp": at(seconds), "value": value}


class TestPercentile(unittest.TestCase):
    def test_interpolates_between_ranks(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(values, 50), 2.5)
        self.assertAlmostEqual(percentile(values, 95), 3.85)
        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 100), 4.0)

    def test_single_value_and_unsorted_input(self) -> None:
        self.assertEqual(percentile([7.0], 95), 7.0)
        self.assertEqual(percentile([3.0, 1.0, 2.0], 50), 2.0)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)
        for bad in (-1, 100.5, True, "50"):
            with self.subTest(q=bad), self.assertRaises(ValueError):
                percentile([1.0], bad)  # type: ignore[arg-type]


class TestRollupTumbling(unittest.TestCase):
    def test_groups_and_summarises(self) -> None:
        records = [rec(0, 1), rec(10, 3), rec(59, 2), rec(60, 10)]
        buckets = rollup_tumbling(records, window_s=60)
        self.assertEqual(len(buckets), 2)
        first, second = buckets
        self.assertEqual(
            first,
            WindowBucket(
                start=BASE,
                end=at(60),
                count=3,
                total=6.0,
                minimum=1.0,
                maximum=3.0,
                mean=2.0,
                p50=2.0,
                p95=2.9,
            ),
        )
        self.assertEqual((second.start, second.count, second.p50, second.p95), (at(60), 1, 10.0, 10.0))

    def test_gap_fills_missing_windows(self) -> None:
        buckets = rollup_tumbling([rec(0, 1), rec(185, 2)], window_s=60)
        self.assertEqual([b.start for b in buckets], [BASE, at(60), at(120), at(180)])
        self.assertEqual([b.count for b in buckets], [1, 0, 0, 1])
        gap = buckets[1]
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)

    def test_aligns_to_epoch_by_default(self) -> None:
        (bucket,) = rollup_tumbling([rec(90, 1)], window_s=60)
        self.assertEqual(bucket.start, at(60))
        self.assertEqual(bucket.end, at(120))
        self.assertEqual((bucket.start - EPOCH) % timedelta(seconds=60), timedelta(0))

    def test_custom_origin(self) -> None:
        (bucket,) = rollup_tumbling([rec(90, 1)], window_s=60, origin=at(30))
        self.assertEqual((bucket.start, bucket.end), (at(90), at(150)))

    def test_window_boundaries_are_half_open(self) -> None:
        records = [rec(59.999999, 1), rec(60, 2)]
        buckets = rollup_tumbling(records, window_s=60)
        self.assertEqual([b.count for b in buckets], [1, 1])
        self.assertEqual(buckets[0].end, buckets[1].start)

    def test_samples_before_epoch(self) -> None:
        buckets = rollup_tumbling([{"timestamp": -1, "value": 5}], window_s=60)
        self.assertEqual(buckets[0].start, EPOCH - timedelta(seconds=60))

    def test_empty_input(self) -> None:
        self.assertEqual(rollup_tumbling([], window_s=60), [])
        self.assertEqual(rollup_tumbling(iter(()), window_s=60), [])

    def test_accepts_timestamp_formats_and_normalises_to_utc(self) -> None:
        epoch_s = (BASE - EPOCH).total_seconds()
        records = [
            {"timestamp": "2026-12-19T12:00:05Z", "value": 1},
            {"timestamp": "2026-12-19T13:00:10+01:00", "value": 2},
            {"timestamp": int(epoch_s) + 20, "value": 3},
            {"timestamp": epoch_s + 30.5, "value": 4.5},
            {"timestamp": datetime(2026, 12, 19, 7, 0, 40, tzinfo=timezone(timedelta(hours=-5))), "value": 5},
        ]
        (bucket,) = rollup_tumbling(records, window_s=60)
        self.assertEqual(bucket.count, 5)
        self.assertEqual(bucket.start, BASE)
        self.assertEqual(bucket.start.tzinfo, UTC)
        self.assertEqual(bucket.total, 15.5)

    def test_output_independent_of_input_order(self) -> None:
        records = [rec(i * 7, (i * 13) % 11) for i in range(40)]
        self.assertEqual(
            rollup_tumbling(records, window_s=30),
            rollup_tumbling(list(reversed(records)), window_s=30),
        )

    def test_p95_on_larger_window(self) -> None:
        records = [rec(i, i + 1) for i in range(20)]
        (bucket,) = rollup_tumbling(records, window_s=60)
        self.assertEqual(bucket.p50, 10.5)
        self.assertAlmostEqual(bucket.p95, 19.05)
        self.assertEqual(bucket.mean, 10.5)

    def test_bucket_is_frozen(self) -> None:
        (bucket,) = rollup_tumbling([rec(0, 1)], window_s=60)
        with self.assertRaises(FrozenInstanceError):
            bucket.count = 2  # type: ignore[misc]

    def test_window_s_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            rollup_tumbling([], 60)  # type: ignore[misc]


class TestRollupFixed(unittest.TestCase):
    def test_emits_every_window_in_range(self) -> None:
        buckets = rollup_fixed([rec(70, 4), rec(80, 6)], start=BASE, end=at(180), window_s=60)
        self.assertEqual([b.start for b in buckets], [BASE, at(60), at(120)])
        self.assertEqual([b.count for b in buckets], [0, 2, 0])
        self.assertEqual(buckets[1].mean, 5.0)
        self.assertEqual(buckets[-1].end, at(180))

    def test_empty_input_is_all_gaps(self) -> None:
        buckets = rollup_fixed([], start=BASE, end=at(120), window_s=60)
        self.assertEqual([b.count for b in buckets], [0, 0])
        self.assertTrue(all(b.p50 is None for b in buckets))

    def test_ignores_samples_outside_range(self) -> None:
        records = [rec(-1, 100), rec(0, 1), rec(119, 2), rec(120, 100)]
        buckets = rollup_fixed(records, start=BASE, end=at(120), window_s=60)
        self.assertEqual([b.count for b in buckets], [1, 1])
        self.assertEqual([b.maximum for b in buckets], [1.0, 2.0])

    def test_range_need_not_be_epoch_aligned(self) -> None:
        buckets = rollup_fixed([rec(15, 1)], start=at(10), end=at(70), window_s=60)
        self.assertEqual([(b.start, b.end, b.count) for b in buckets], [(at(10), at(70), 1)])

    def test_accepts_string_bounds(self) -> None:
        buckets = rollup_fixed(
            [rec(0, 1)], start="2026-12-19T12:00:00Z", end="2026-12-19T13:02:00+01:00", window_s=60
        )
        self.assertEqual([(b.start, b.count) for b in buckets], [(BASE, 1), (at(60), 0)])
        with self.assertRaises(ValueError):
            rollup_fixed([], start="2026-12-19T12:00:00Z", end="2026-12-19T12:00:00+00:00", window_s=60)

    def test_invalid_range_raises(self) -> None:
        for start, end in ((at(60), BASE), (BASE, BASE)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], start=start, end=end, window_s=60)
        with self.assertRaises(ValueError):
            rollup_fixed([], start=BASE, end=at(90), window_s=60)

    def test_validates_records_outside_range(self) -> None:
        with self.assertRaises(ValueError):
            rollup_fixed([rec(500, math.nan)], start=BASE, end=at(60), window_s=60)


class TestValidation(unittest.TestCase):
    def test_invalid_window_raises(self) -> None:
        for bad in (0, -60, 1.5, True, "60", None):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                rollup_tumbling([], window_s=bad)  # type: ignore[arg-type]
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                rollup_fixed([], start=BASE, end=at(60), window_s=bad)  # type: ignore[arg-type]

    def test_malformed_records_raise(self) -> None:
        for record in (
            "not a mapping",
            None,
            {"value": 1},
            {"timestamp": BASE},
            {"timestamp": BASE, "value": "1"},
            {"timestamp": BASE, "value": True},
            {"timestamp": BASE, "value": None},
            {"timestamp": BASE, "value": math.inf},
            {"timestamp": BASE, "value": math.nan},
            {"timestamp": BASE, "value": 10**400},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                rollup_tumbling([record], window_s=60)  # type: ignore[list-item]

    def test_invalid_timestamps_raise(self) -> None:
        for ts in (
            datetime(2026, 12, 19, 12, 0),
            "2026-12-19T12:00:00",
            "yesterday",
            "",
            True,
            None,
            math.nan,
            1e20,
            [2026, 12, 19],
        ):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                rollup_tumbling([{"timestamp": ts, "value": 1}], window_s=60)

    def test_error_names_offending_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            rollup_tumbling([rec(0, 1), {"timestamp": BASE, "value": "x"}], window_s=60)

    def test_invalid_origin_and_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            rollup_tumbling([], window_s=60, origin=datetime(2026, 1, 1))
        with self.assertRaises(ValueError):
            rollup_fixed([], start="soon", end=at(60), window_s=60)


if __name__ == "__main__":
    unittest.main()
