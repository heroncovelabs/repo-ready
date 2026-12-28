import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready import d28c_window_rollup_135 as rollup
from repo_ready.d28c_window_rollup_135 import (
    Sample,
    WindowBucket,
    fixed_rollup,
    parse_sample,
    percentile,
    tumbling_rollup,
)

BASE = 1_767_225_600  # 2026-01-01T00:00:00Z


def rec(metric: str, offset: float, value: float) -> dict[str, object]:
    return {"metric": metric, "ts": BASE + offset, "value": value}


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [5.0, 1.0, 4.0, 2.0, 3.0]
        self.assertEqual(percentile(values, 50), 3.0)
        self.assertEqual(percentile(values, 95), 5.0)
        self.assertEqual(percentile(values, 100), 5.0)
        self.assertEqual(percentile(values, 1), 1.0)

    def test_twenty_values(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(percentile(values, 50), 10.0)
        self.assertEqual(percentile(values, 95), 19.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.5], 50), 7.5)
        self.assertEqual(percentile([7.5], 95), 7.5)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)
        for bad in (0, -1, 100.5, True, "50"):
            with self.subTest(q=bad), self.assertRaises(ValueError):
                percentile([1.0], bad)  # type: ignore[arg-type]


class TestParseSample(unittest.TestCase):
    def test_epoch_and_strip(self) -> None:
        self.assertEqual(
            parse_sample({"metric": " latency ", "ts": BASE, "value": 3}),
            Sample(metric="latency", ts=float(BASE), value=3.0),
        )

    def test_iso_and_datetime_timestamps(self) -> None:
        expected = float(BASE + 90)
        for ts in (
            "2026-01-01T00:01:30Z",
            "2026-01-01T01:01:30+01:00",
            datetime(2026, 1, 1, 0, 1, 30, tzinfo=timezone.utc),
            datetime(2025, 12, 31, 19, 1, 30, tzinfo=timezone(timedelta(hours=-5))),
        ):
            with self.subTest(ts=ts):
                self.assertEqual(parse_sample({"metric": "m", "ts": ts, "value": 1}).ts, expected)

    def test_malformed_records(self) -> None:
        for record in (
            ["metric", "ts", "value"],
            {"ts": BASE, "value": 1},
            {"metric": "  ", "ts": BASE, "value": 1},
            {"metric": 3, "ts": BASE, "value": 1},
            {"metric": "m", "value": 1},
            {"metric": "m", "ts": BASE},
            {"metric": "m", "ts": "2026-01-01T00:00:00", "value": 1},
            {"metric": "m", "ts": datetime(2026, 1, 1), "value": 1},
            {"metric": "m", "ts": "yesterday", "value": 1},
            {"metric": "m", "ts": True, "value": 1},
            {"metric": "m", "ts": None, "value": 1},
            {"metric": "m", "ts": float("nan"), "value": 1},
            {"metric": "m", "ts": BASE, "value": "1"},
            {"metric": "m", "ts": BASE, "value": False},
            {"metric": "m", "ts": BASE, "value": float("inf")},
            {"metric": "m", "ts": BASE, "value": None},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_sample(record)  # type: ignore[arg-type]


class TestTumblingRollup(unittest.TestCase):
    def test_happy_path_with_gap_fill(self) -> None:
        records = [
            rec("cpu", 0, 1.0),
            rec("cpu", 30, 3.0),
            rec("cpu", 59.9, 2.0),
            rec("cpu", 185, 10.0),
        ]
        buckets = tumbling_rollup(records, width_s=60)
        self.assertEqual([b.start - BASE for b in buckets], [0, 60, 120, 180])
        self.assertEqual([b.count for b in buckets], [3, 0, 0, 1])
        self.assertEqual(
            buckets[0],
            WindowBucket("cpu", BASE, BASE + 60, 3, 6.0, 1.0, 3.0, 2.0, 3.0),
        )
        self.assertEqual(
            buckets[1],
            WindowBucket("cpu", BASE + 60, BASE + 120, 0, 0.0, None, None, None, None),
        )
        self.assertTrue(buckets[1].is_gap)
        self.assertFalse(buckets[3].is_gap)
        self.assertEqual(buckets[3].p50, 10.0)

    def test_boundary_belongs_to_next_window(self) -> None:
        buckets = tumbling_rollup([rec("m", 0, 1.0), rec("m", 60, 2.0)], width_s=60)
        self.assertEqual([(b.start - BASE, b.count) for b in buckets], [(0, 1), (60, 1)])

    def test_origin_shifts_alignment(self) -> None:
        buckets = tumbling_rollup([rec("m", 10, 1.0), rec("m", 50, 2.0)], width_s=60, origin=BASE + 30)
        self.assertEqual([(b.start - BASE, b.end - BASE, b.count) for b in buckets], [(-30, 30, 1), (30, 90, 1)])

    def test_negative_epoch_floors(self) -> None:
        (bucket,) = tumbling_rollup([{"metric": "m", "ts": -1, "value": 1}], width_s=60)
        self.assertEqual((bucket.start, bucket.end), (-60, 0))

    def test_metrics_have_independent_ranges_and_sorted_output(self) -> None:
        records = [rec("zeta", 300, 1.0), rec("alpha", 0, 1.0), rec("alpha", 120, 2.0)]
        buckets = tumbling_rollup(records, width_s=60)
        self.assertEqual(
            [(b.metric, b.start - BASE) for b in buckets],
            [("alpha", 0), ("alpha", 60), ("alpha", 120), ("zeta", 300)],
        )

    def test_order_independent(self) -> None:
        records = [rec("b", 5, 4.0), rec("a", 70, 2.0), rec("a", 1, 9.0), rec("a", 2, 1.0)]
        self.assertEqual(
            tumbling_rollup(records, width_s=60),
            tumbling_rollup(list(reversed(records)), width_s=60),
        )

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(tumbling_rollup([], width_s=60), [])
        buckets = tumbling_rollup((rec("m", i, float(i)) for i in range(3)), width_s=60)
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0].total, 3.0)

    def test_iso_rendering(self) -> None:
        (bucket,) = tumbling_rollup([rec("m", 0, 1.0)], width_s=3600)
        self.assertEqual(bucket.start_iso, "2026-01-01T00:00:00Z")
        self.assertEqual(bucket.end_iso, "2026-01-01T01:00:00Z")

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"width_s": 0},
            {"width_s": -60},
            {"width_s": 1.5},
            {"width_s": True},
            {"width_s": 60, "origin": "0"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tumbling_rollup([], **kwargs)  # type: ignore[arg-type]

    def test_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            tumbling_rollup([], 60)  # type: ignore[misc]

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            tumbling_rollup([rec("m", 0, 1.0), {"metric": "m", "ts": "bad", "value": 1}], width_s=60)

    def test_bucket_budget(self) -> None:
        at_limit = [rec("m", 0, 1.0), rec("m", rollup.MAX_BUCKETS - 1, 1.0)]
        self.assertEqual(len(tumbling_rollup(at_limit, width_s=1)), rollup.MAX_BUCKETS)
        with self.assertRaises(ValueError):
            tumbling_rollup([rec("m", 0, 1.0), rec("m", rollup.MAX_BUCKETS, 1.0)], width_s=1)


class TestFixedRollup(unittest.TestCase):
    def test_full_range_is_gap_filled(self) -> None:
        records = [rec("req", 65, 4.0), rec("req", 70, 2.0)]
        buckets = fixed_rollup(records, start=BASE, end=BASE + 240, width_s=60)
        self.assertEqual([(b.start - BASE, b.count) for b in buckets], [(0, 0), (60, 2), (120, 0), (180, 0)])
        self.assertEqual((buckets[1].minimum, buckets[1].maximum, buckets[1].p50, buckets[1].p95), (2.0, 4.0, 2.0, 4.0))

    def test_out_of_range_samples_dropped(self) -> None:
        records = [rec("m", -1, 100.0), rec("m", 0, 1.0), rec("m", 119.5, 2.0), rec("m", 120, 100.0), rec("gone", 500, 1.0)]
        buckets = fixed_rollup(records, start=BASE, end=BASE + 120, width_s=60)
        self.assertEqual([(b.metric, b.count, b.total) for b in buckets], [("m", 1, 1.0), ("m", 1, 2.0)])

    def test_windows_align_to_start(self) -> None:
        buckets = fixed_rollup([rec("m", 45, 1.0)], start=BASE + 30, end=BASE + 90, width_s=30)
        self.assertEqual([(b.start - BASE, b.count) for b in buckets], [(30, 1), (60, 0)])

    def test_multiple_metrics_sorted(self) -> None:
        records = [rec("b", 0, 1.0), rec("a", 61, 1.0)]
        buckets = fixed_rollup(records, start=BASE, end=BASE + 120, width_s=60)
        self.assertEqual([(b.metric, b.start - BASE, b.count) for b in buckets], [("a", 0, 0), ("a", 60, 1), ("b", 0, 1), ("b", 60, 0)])

    def test_p95_over_many_samples(self) -> None:
        records = [rec("lat", i, float(100 - i)) for i in range(100)]
        (bucket,) = fixed_rollup(records, start=BASE, end=BASE + 100, width_s=100)
        self.assertEqual((bucket.count, bucket.p50, bucket.p95), (100, 50.0, 95.0))
        self.assertEqual(bucket.total, 5050.0)

    def test_empty_input(self) -> None:
        self.assertEqual(fixed_rollup([], start=BASE, end=BASE + 60, width_s=60), [])

    def test_invalid_ranges(self) -> None:
        for kwargs in (
            {"start": BASE, "end": BASE, "width_s": 60},
            {"start": BASE, "end": BASE - 60, "width_s": 60},
            {"start": BASE, "end": BASE + 90, "width_s": 60},
            {"start": float(BASE), "end": BASE + 60, "width_s": 60},
            {"start": BASE, "end": None, "width_s": 60},
            {"start": BASE, "end": BASE + 60, "width_s": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fixed_rollup([], **kwargs)  # type: ignore[arg-type]

    def test_bucket_budget(self) -> None:
        with self.assertRaises(ValueError):
            fixed_rollup([rec("m", 0, 1.0)], start=BASE, end=BASE + rollup.MAX_BUCKETS + 1, width_s=1)

    def test_bucket_is_frozen(self) -> None:
        (bucket,) = fixed_rollup([rec("m", 0, 1.0)], start=BASE, end=BASE + 60, width_s=60)
        with self.assertRaises(FrozenInstanceError):
            bucket.count = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
