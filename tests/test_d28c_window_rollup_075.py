import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_075 import (
    MAX_BUCKETS,
    MetricPoint,
    WindowRollup,
    parse_record,
    parse_timestamp,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def rec(seconds: float, metric: str, value: float) -> dict[str, object]:
    return {"timestamp": at(seconds), "metric": metric, "value": value}


class TestParseTimestamp(unittest.TestCase):
    def test_accepted_forms_normalise_to_utc(self) -> None:
        expected = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
        for raw in (
            expected,
            datetime(2026, 1, 1, 14, 0, tzinfo=timezone(timedelta(hours=2))),
            "2026-01-01T12:00:00Z",
            " 2026-01-01T07:00:00-05:00 ",
            int(expected.timestamp()),
            expected.timestamp(),
        ):
            with self.subTest(raw=raw):
                parsed = parse_timestamp(raw)
                self.assertEqual(parsed, expected)
                self.assertIs(parsed.tzinfo, UTC)

    def test_fractional_epoch_seconds(self) -> None:
        self.assertEqual(parse_timestamp(0.5), datetime(1970, 1, 1, 0, 0, 0, 500000, tzinfo=UTC))

    def test_invalid_timestamps_raise(self) -> None:
        for raw in (
            datetime(2026, 1, 1),
            "2026-01-01T12:00:00",
            "2026-01-01",
            "yesterday",
            "",
            True,
            float("nan"),
            float("inf"),
            1e20,
            None,
            [2026],
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_timestamp(raw)


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        point = parse_record({"timestamp": "2026-01-01T00:00:00Z", "metric": " latency ", "value": 3})
        self.assertEqual(point, MetricPoint(T0, "latency", 3.0))
        self.assertIsInstance(point.value, float)

    def test_malformed_records_raise(self) -> None:
        for record in (
            None,
            ["2026-01-01T00:00:00Z", "m", 1],
            {"metric": "m", "value": 1},
            {"timestamp": 0, "value": 1},
            {"timestamp": 0, "metric": "m"},
            {"timestamp": 0, "metric": "  ", "value": 1},
            {"timestamp": 0, "metric": 7, "value": 1},
            {"timestamp": 0, "metric": "m", "value": "1"},
            {"timestamp": 0, "metric": "m", "value": True},
            {"timestamp": 0, "metric": "m", "value": float("nan")},
            {"timestamp": 0, "metric": "m", "value": float("-inf")},
            {"timestamp": "bad", "metric": "m", "value": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_record(record)

    def test_missing_fields_are_named(self) -> None:
        with self.assertRaisesRegex(ValueError, "metric, value"):
            parse_record({"timestamp": 0})


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = list(range(1, 21))
        self.assertEqual(percentile(values, 50), 10)
        self.assertEqual(percentile(values, 95), 19)
        self.assertEqual(percentile(values, 100), 20)
        self.assertEqual(percentile(values, 1), 1)

    def test_order_independent_and_single_value(self) -> None:
        self.assertEqual(percentile([5.0, 1.0, 3.0], 50), 3.0)
        self.assertEqual(percentile([4.0], 95), 4.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)
        for q in (0, -1, 100.5, True, "50"):
            with self.subTest(q=q), self.assertRaises(ValueError):
                percentile([1.0], q)  # type: ignore[arg-type]


class TestRollupFixed(unittest.TestCase):
    def test_summarises_window_per_metric(self) -> None:
        records = [rec(i, "latency", float(i + 1)) for i in range(20)] + [rec(5, "errors", 2)]
        result = rollup_fixed(records, start=T0, end=at(60))
        self.assertEqual([r.metric for r in result], ["errors", "latency"])
        latency = result[1]
        self.assertEqual(
            latency,
            WindowRollup(
                metric="latency",
                start=T0,
                end=at(60),
                count=20,
                total=210.0,
                minimum=1.0,
                maximum=20.0,
                mean=10.5,
                p50=10.0,
                p95=19.0,
            ),
        )
        self.assertFalse(latency.is_gap)

    def test_half_open_boundaries(self) -> None:
        records = [rec(-1, "m", 100), rec(0, "m", 1), rec(59, "m", 2), rec(60, "m", 100)]
        (result,) = rollup_fixed(records, start=T0, end=at(60))
        self.assertEqual((result.count, result.total, result.maximum), (2, 3.0, 2.0))

    def test_gap_row_for_metric_outside_window(self) -> None:
        records = [rec(10, "a", 1), rec(500, "b", 1)]
        result = rollup_fixed(records, start="2026-01-01T00:00:00Z", end="2026-01-01T00:01:00Z")
        self.assertEqual(
            result[1],
            WindowRollup("b", T0, at(60), 0, 0.0, None, None, None, None, None),
        )
        self.assertTrue(result[1].is_gap)

    def test_empty_input(self) -> None:
        self.assertEqual(rollup_fixed([], start=T0, end=at(60)), [])

    def test_invalid_bounds_raise(self) -> None:
        for start, end in ((at(60), T0), (T0, T0), (datetime(2026, 1, 1), at(60)), ("nope", at(60))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_fixed([], start=start, end=end)

    def test_bounds_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            rollup_fixed([], T0, at(60))  # type: ignore[misc]


class TestRollupTumbling(unittest.TestCase):
    def test_epoch_aligned_windows_with_gap_filling(self) -> None:
        records = [rec(5, "m", 1), rec(30, "m", 3), rec(150, "m", 7)]
        result = rollup_tumbling(records, window_seconds=60)
        self.assertEqual([r.start for r in result], [T0, at(60), at(120)])
        self.assertEqual([r.end for r in result], [at(60), at(120), at(180)])
        self.assertEqual([r.count for r in result], [2, 0, 1])
        self.assertEqual(result[0].mean, 2.0)
        self.assertTrue(result[1].is_gap)
        self.assertIsNone(result[1].p50)
        self.assertEqual((result[2].p50, result[2].p95), (7.0, 7.0))

    def test_alignment_ignores_first_timestamp_offset(self) -> None:
        result = rollup_tumbling([rec(90, "m", 1)], window_seconds=60)
        self.assertEqual([(r.start, r.end) for r in result], [(at(60), at(120))])

    def test_boundary_value_starts_next_window(self) -> None:
        result = rollup_tumbling([rec(0, "m", 1), rec(60, "m", 2)], window_seconds=60)
        self.assertEqual([(r.start, r.count) for r in result], [(T0, 1), (at(60), 1)])

    def test_all_metrics_share_the_same_windows(self) -> None:
        records = [rec(0, "b", 1), rec(130, "a", 2)]
        result = rollup_tumbling(records, window_seconds=60)
        self.assertEqual(
            [(r.metric, r.start, r.count) for r in result],
            [
                ("a", T0, 0),
                ("a", at(60), 0),
                ("a", at(120), 1),
                ("b", T0, 1),
                ("b", at(60), 0),
                ("b", at(120), 0),
            ],
        )

    def test_explicit_bounds_fill_and_filter(self) -> None:
        records = [rec(-30, "m", 100), rec(70, "m", 4), rec(200, "m", 100)]
        result = rollup_tumbling(records, window_seconds=60, start=T0, end=at(180))
        self.assertEqual([r.start for r in result], [T0, at(60), at(120)])
        self.assertEqual([r.total for r in result], [0.0, 4.0, 0.0])

    def test_explicit_bounds_with_no_points_inside(self) -> None:
        result = rollup_tumbling([rec(-30, "m", 1)], window_seconds=60, start=T0, end=at(120))
        self.assertEqual([r.count for r in result], [0, 0])

    def test_deterministic_regardless_of_input_order(self) -> None:
        records = [rec(i * 17, metric, float(i % 7)) for i in range(40) for metric in ("x", "y")]
        forward = rollup_tumbling(records, window_seconds=120)
        backward = rollup_tumbling(list(reversed(records)), window_seconds=120)
        self.assertEqual(forward, backward)
        self.assertEqual(forward, sorted(forward, key=lambda r: (r.metric, r.start)))

    def test_mixed_timestamp_forms_and_generator_input(self) -> None:
        records = (
            {"timestamp": raw, "metric": "m", "value": 1}
            for raw in (T0, "2026-01-01T01:00:30+01:00", T0.timestamp() + 59.999)
        )
        (result,) = rollup_tumbling(records, window_seconds=60)
        self.assertEqual((result.start, result.count), (T0, 3))

    def test_empty_input(self) -> None:
        self.assertEqual(rollup_tumbling([], window_seconds=60), [])
        self.assertEqual(rollup_tumbling([], window_seconds=60, start=T0, end=at(60)), [])

    def test_invalid_window_seconds_raise(self) -> None:
        for size in (0, -60, 1.5, True, "60", None):
            with self.subTest(size=size), self.assertRaises(ValueError):
                rollup_tumbling([rec(0, "m", 1)], window_seconds=size)  # type: ignore[arg-type]

    def test_invalid_bounds_raise(self) -> None:
        for start, end in ((T0, None), (None, at(60)), (at(60), T0), (at(30), at(120)), (T0, at(90))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                rollup_tumbling([rec(0, "m", 1)], window_seconds=60, start=start, end=end)

    def test_invalid_bounds_raise_even_without_records(self) -> None:
        with self.assertRaises(ValueError):
            rollup_tumbling([], window_seconds=60, start=at(30), end=at(120))

    def test_too_many_windows_raise(self) -> None:
        records = [rec(0, "m", 1), rec(MAX_BUCKETS, "m", 1)]
        with self.assertRaisesRegex(ValueError, "limit"):
            rollup_tumbling(records, window_seconds=1)

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            rollup_tumbling([rec(0, "m", 1), {"timestamp": 0, "metric": "m"}], window_seconds=60)

    def test_rollup_is_frozen(self) -> None:
        (result,) = rollup_tumbling([rec(0, "m", 1)], window_seconds=60)
        with self.assertRaises(FrozenInstanceError):
            result.count = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
