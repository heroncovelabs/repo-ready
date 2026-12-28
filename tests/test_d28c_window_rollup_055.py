import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_055 import (
    MetricPoint,
    WindowBucket,
    WindowRollupError,
    parse_points,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 12, 1, tzinfo=UTC)


def rec(metric: str, seconds: float, value: float) -> dict[str, object]:
    return {"metric": metric, "timestamp": T0 + timedelta(seconds=seconds), "value": value}


def spans(buckets: list[WindowBucket]) -> list[tuple[str, int, int]]:
    return [(b.metric, int((b.start - T0).total_seconds()), b.count) for b in buckets]


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(percentile(values, 50), 10.0)
        self.assertEqual(percentile(values, 95), 19.0)
        self.assertEqual(percentile(values, 100), 20.0)
        self.assertEqual(percentile(values, 0), 1.0)

    def test_unsorted_and_single_value(self) -> None:
        self.assertEqual(percentile([3.0, 1.0, 2.0], 50), 2.0)
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_invalid(self) -> None:
        with self.assertRaises(WindowRollupError):
            percentile([], 50)
        for q in (-1, 100.5, True, "50"):
            with self.subTest(q=q), self.assertRaises(WindowRollupError):
                percentile([1.0], q)  # type: ignore[arg-type]


class TestParsePoints(unittest.TestCase):
    def test_accepts_all_timestamp_forms(self) -> None:
        epoch = T0.timestamp()
        points = parse_points(
            [
                {"metric": "a", "timestamp": T0, "value": 1},
                {"metric": "a", "timestamp": "2026-12-01T00:00:00Z", "value": 2.5},
                {"metric": "a", "timestamp": "2026-12-01T05:30:00+05:30", "value": 3},
                {"metric": "a", "timestamp": epoch, "value": 4},
                {"metric": "a", "timestamp": int(epoch), "value": 5, "extra": "ignored"},
            ]
        )
        self.assertEqual({p.timestamp for p in points}, {T0})
        self.assertTrue(all(p.timestamp.tzinfo == UTC for p in points))
        self.assertEqual([p.value for p in points], [1.0, 2.5, 3.0, 4.0, 5.0])

    def test_strips_metric_and_keeps_order(self) -> None:
        points = parse_points([rec(" b ", 5, 1), rec("a", 0, 2)])
        self.assertEqual([p.metric for p in points], ["b", "a"])

    def test_empty(self) -> None:
        self.assertEqual(parse_points([]), [])

    def test_point_is_frozen(self) -> None:
        point = MetricPoint("a", T0, 1.0)
        with self.assertRaises(FrozenInstanceError):
            point.value = 2.0  # type: ignore[misc]

    def test_malformed_records(self) -> None:
        cases = {
            "not a mapping": ["oops"],
            "missing metric": [{"timestamp": T0, "value": 1}],
            "missing timestamp": [{"metric": "a", "value": 1}],
            "missing value": [{"metric": "a", "timestamp": T0}],
            "empty metric": [{"metric": "  ", "timestamp": T0, "value": 1}],
            "non-str metric": [{"metric": 3, "timestamp": T0, "value": 1}],
            "bool value": [{"metric": "a", "timestamp": T0, "value": True}],
            "str value": [{"metric": "a", "timestamp": T0, "value": "1"}],
            "nan value": [{"metric": "a", "timestamp": T0, "value": float("nan")}],
            "inf value": [{"metric": "a", "timestamp": T0, "value": float("inf")}],
            "naive datetime": [{"metric": "a", "timestamp": datetime(2026, 12, 1), "value": 1}],
            "naive string": [{"metric": "a", "timestamp": "2026-12-01T00:00:00", "value": 1}],
            "bad string": [{"metric": "a", "timestamp": "yesterday", "value": 1}],
            "bool timestamp": [{"metric": "a", "timestamp": False, "value": 1}],
            "nan timestamp": [{"metric": "a", "timestamp": float("nan"), "value": 1}],
            "huge timestamp": [{"metric": "a", "timestamp": 1e20, "value": 1}],
            "list timestamp": [{"metric": "a", "timestamp": [2026], "value": 1}],
        }
        for name, records in cases.items():
            with self.subTest(name), self.assertRaises(WindowRollupError):
                parse_points(records)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, r"record 1: missing 'value'"):
            parse_points([rec("a", 0, 1), {"metric": "a", "timestamp": T0}])

    def test_rejects_non_iterable_of_records(self) -> None:
        for records in ("abc", {"metric": "a"}):
            with self.subTest(records=records), self.assertRaises(WindowRollupError):
                parse_points(records)  # type: ignore[arg-type]


class TestRollupTumbling(unittest.TestCase):
    def test_happy_path_summaries(self) -> None:
        records = [rec("latency", s, v) for s, v in [(0, 10), (10, 30), (20, 20), (59, 40)]]
        records.append(rec("latency", 60, 5))
        buckets = rollup_tumbling(records, width_s=60)
        self.assertEqual(len(buckets), 2)
        first, second = buckets
        self.assertEqual((first.start, first.end), (T0, T0 + timedelta(seconds=60)))
        self.assertEqual(first.count, 4)
        self.assertEqual(first.total, 100.0)
        self.assertEqual((first.minimum, first.maximum, first.mean), (10.0, 40.0, 25.0))
        self.assertEqual((first.p50, first.p95), (20.0, 40.0))
        self.assertFalse(first.is_gap)
        self.assertEqual((second.count, second.p50, second.p95), (1, 5.0, 5.0))

    def test_fills_missing_buckets(self) -> None:
        records = [rec("a", 0, 1), rec("a", 185, 2)]
        buckets = rollup_tumbling(records, width_s=60)
        self.assertEqual(spans(buckets), [("a", 0, 1), ("a", 60, 0), ("a", 120, 0), ("a", 180, 1)])
        gap = buckets[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)

    def test_without_gap_filling(self) -> None:
        records = [rec("a", 185, 2), rec("a", 0, 1)]
        buckets = rollup_tumbling(records, width_s=60, fill_gaps=False)
        self.assertEqual(spans(buckets), [("a", 0, 1), ("a", 180, 1)])

    def test_metrics_share_global_span_and_sorted_order(self) -> None:
        records = [rec("b", 60, 1), rec("a", 0, 1), rec("b", 120, 2)]
        buckets = rollup_tumbling(records, width_s=60)
        self.assertEqual(
            spans(buckets),
            [("a", 0, 1), ("a", 60, 0), ("a", 120, 0), ("b", 0, 0), ("b", 60, 1), ("b", 120, 1)],
        )

    def test_output_independent_of_input_order(self) -> None:
        records = [rec(m, s, v) for m, s, v in [("b", 5, 1), ("a", 70, 2), ("a", 3, 3), ("b", 61, 4)]]
        expected = rollup_tumbling(records, width_s=60)
        self.assertEqual(rollup_tumbling(list(reversed(records)), width_s=60), expected)

    def test_boundary_timestamps_are_half_open(self) -> None:
        records = [rec("a", 59.999999, 1), rec("a", 60, 2)]
        buckets = rollup_tumbling(records, width_s=60)
        self.assertEqual(spans(buckets), [("a", 0, 1), ("a", 60, 1)])
        self.assertEqual(buckets[1].minimum, 2.0)

    def test_epoch_alignment_and_pre_epoch(self) -> None:
        buckets = rollup_tumbling(
            [{"metric": "a", "timestamp": -1, "value": 1}, {"metric": "a", "timestamp": 0, "value": 2}],
            width_s=3600,
        )
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        self.assertEqual([b.start for b in buckets], [epoch - timedelta(hours=1), epoch])

    def test_explicit_bounds_filter_and_fill(self) -> None:
        records = [rec("a", -60, 9), rec("a", 65, 1), rec("a", 180, 9)]
        buckets = rollup_tumbling(
            records, width_s=60, start=T0, end=T0 + timedelta(seconds=180)
        )
        self.assertEqual(spans(buckets), [("a", 0, 0), ("a", 60, 1), ("a", 120, 0)])

    def test_bounds_accept_iso_strings(self) -> None:
        buckets = rollup_tumbling(
            [], width_s=3600, start="2026-12-01T00:00:00Z", end="2026-12-01T02:00:00Z", metrics=["a"]
        )
        self.assertEqual(spans(buckets), [("a", 0, 0), ("a", 3600, 0)])

    def test_only_start_bound(self) -> None:
        buckets = rollup_tumbling([rec("a", 120, 1), rec("a", -1, 1)], width_s=60, start=T0)
        self.assertEqual(spans(buckets), [("a", 0, 0), ("a", 60, 0), ("a", 120, 1)])

    def test_metric_outside_bounds_still_reported(self) -> None:
        records = [rec("a", 0, 1), rec("b", 600, 1)]
        buckets = rollup_tumbling(records, width_s=60, start=T0, end=T0 + timedelta(seconds=60))
        self.assertEqual(spans(buckets), [("a", 0, 1), ("b", 0, 0)])

    def test_empty_inputs(self) -> None:
        self.assertEqual(rollup_tumbling([], width_s=60), [])
        self.assertEqual(rollup_tumbling([], width_s=60, metrics=["a"]), [])
        self.assertEqual(rollup_tumbling([], width_s=60, start=T0, end=T0 + timedelta(minutes=2)), [])

    def test_bucket_is_frozen(self) -> None:
        bucket = rollup_tumbling([rec("a", 0, 1)], width_s=60)[0]
        with self.assertRaises(FrozenInstanceError):
            bucket.count = 2  # type: ignore[misc]

    def test_invalid_width(self) -> None:
        for width in (0, -60, 1.5, True, "60", None):
            with self.subTest(width=width), self.assertRaises(WindowRollupError):
                rollup_tumbling([], width_s=width)  # type: ignore[arg-type]

    def test_invalid_bounds(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "aligned"):
            rollup_tumbling([], width_s=60, start=T0 + timedelta(seconds=1))
        with self.assertRaisesRegex(WindowRollupError, "aligned"):
            rollup_tumbling([], width_s=60, end=T0 + timedelta(seconds=30))
        with self.assertRaisesRegex(WindowRollupError, "after start"):
            rollup_tumbling([], width_s=60, start=T0, end=T0)
        with self.assertRaisesRegex(WindowRollupError, "timezone-aware"):
            rollup_tumbling([], width_s=60, start=datetime(2026, 12, 1))

    def test_invalid_metrics_argument(self) -> None:
        with self.assertRaises(WindowRollupError):
            rollup_tumbling([], width_s=60, metrics="abc")
        with self.assertRaises(WindowRollupError):
            rollup_tumbling([], width_s=60, metrics=["a", ""])

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "record 1"):
            rollup_tumbling([rec("a", 0, 1), {"metric": "a", "timestamp": T0, "value": None}], width_s=60)


class TestRollupFixed(unittest.TestCase):
    END = T0 + timedelta(hours=1)

    def test_happy_path(self) -> None:
        values = [float(v) for v in range(1, 21)]
        records = [rec("cpu", i * 60, v) for i, v in enumerate(values)]
        (bucket,) = rollup_fixed(records, start=T0, end=self.END)
        self.assertEqual((bucket.start, bucket.end), (T0, self.END))
        self.assertEqual(bucket.count, 20)
        self.assertEqual(bucket.total, 210.0)
        self.assertEqual(bucket.mean, 10.5)
        self.assertEqual((bucket.p50, bucket.p95), (10.0, 19.0))

    def test_window_is_half_open_and_metrics_sorted(self) -> None:
        records = [rec("b", 0, 1), rec("a", 3600, 5), rec("a", -1, 5), rec("a", 3599, 2)]
        buckets = rollup_fixed(records, start=T0, end=self.END)
        self.assertEqual([(b.metric, b.count, b.total) for b in buckets], [("a", 1, 2.0), ("b", 1, 1.0)])

    def test_gap_filled_metrics(self) -> None:
        buckets = rollup_fixed([rec("a", 10, 1)], start=T0, end=self.END, metrics=["z", "a"])
        self.assertEqual([(b.metric, b.is_gap) for b in buckets], [("a", False), ("z", True)])

    def test_empty_input(self) -> None:
        self.assertEqual(rollup_fixed([], start=T0, end=self.END), [])

    def test_mixed_offsets_normalised_to_utc(self) -> None:
        buckets = rollup_fixed(
            [rec("a", 0, 1)], start="2026-12-01T01:00:00+01:00", end="2026-12-01T01:00:00Z"
        )
        self.assertEqual(buckets[0].start, T0)
        self.assertEqual(buckets[0].start.tzinfo, UTC)
        self.assertEqual(buckets[0].count, 1)

    def test_invalid_window(self) -> None:
        with self.assertRaises(WindowRollupError):
            rollup_fixed([], start=self.END, end=T0)
        with self.assertRaises(WindowRollupError):
            rollup_fixed([], start=T0, end=T0)
        with self.assertRaises(WindowRollupError):
            rollup_fixed([], start="not-a-date", end=self.END)


if __name__ == "__main__":
    unittest.main()
