import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_005 import (
    EPOCH,
    MetricPoint,
    RollupResult,
    WindowRollupError,
    parse_record,
    parse_records,
    percentile,
    rollup_fixed,
    rollup_tumbling,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


def at(seconds: float, value: float) -> MetricPoint:
    return MetricPoint(T0 + timedelta(seconds=seconds), value)


class TestMetricPoint(unittest.TestCase):
    def test_normalizes_offset_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        point = MetricPoint(datetime(2026, 1, 1, 2, 0, tzinfo=plus_two), 3)
        self.assertEqual(point.timestamp, T0)
        self.assertIs(point.timestamp.tzinfo, UTC)
        self.assertIsInstance(point.value, float)

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "timezone-aware"):
            MetricPoint(datetime(2026, 1, 1), 1.0)

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "must be a datetime"):
            MetricPoint("2026-01-01T00:00:00Z", 1.0)  # type: ignore[arg-type]

    def test_rejects_bad_values(self) -> None:
        for bad in (True, "1", None, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad), self.assertRaises(WindowRollupError):
                MetricPoint(T0, bad)  # type: ignore[arg-type]


class TestParseRecord(unittest.TestCase):
    def test_parses_iso_string_with_z(self) -> None:
        point = parse_record({"timestamp": "2026-01-01T00:00:30Z", "value": 4})
        self.assertEqual(point, MetricPoint(T0 + timedelta(seconds=30), 4.0))

    def test_accepts_aware_datetime(self) -> None:
        self.assertEqual(parse_record({"timestamp": T0, "value": 1.5}).value, 1.5)

    def test_malformed_records(self) -> None:
        cases = {
            "not a mapping": ["timestamp", 1],
            "missing value": {"timestamp": T0},
            "missing both": {},
            "bad iso": {"timestamp": "yesterday", "value": 1},
            "naive iso": {"timestamp": "2026-01-01T00:00:00", "value": 1},
            "bad value": {"timestamp": T0, "value": "x"},
        }
        for name, record in cases.items():
            with self.subTest(name), self.assertRaises(WindowRollupError):
                parse_record(record)

    def test_missing_fields_are_named(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "timestamp, value"):
            parse_record({})

    def test_parse_records_reports_index(self) -> None:
        records = [{"timestamp": T0, "value": 1}, {"timestamp": T0}]
        with self.assertRaisesRegex(WindowRollupError, r"^record 1: "):
            parse_records(records)

    def test_parse_records_empty(self) -> None:
        self.assertEqual(parse_records([]), [])


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [5.0, 1.0, 4.0, 2.0, 3.0]
        self.assertEqual(percentile(values, 50), 3.0)
        self.assertEqual(percentile(values, 95), 5.0)
        self.assertEqual(percentile(values, 100), 5.0)
        self.assertEqual(percentile(values, 1), 1.0)

    def test_even_count_uses_lower_middle(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 50), 2.0)

    def test_p95_of_twenty_values(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(percentile(values, 95), 19.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.0], 50), 7.0)

    def test_invalid(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "empty"):
            percentile([], 50)
        for pct in (0, -1, 100.1, True, "50"):
            with self.subTest(pct=pct), self.assertRaises(WindowRollupError):
                percentile([1.0], pct)  # type: ignore[arg-type]


class TestRollupFixed(unittest.TestCase):
    def test_happy_path_with_gap_fill(self) -> None:
        points = [at(10, 1), at(50, 3), at(59.999, 2), at(150, 10)]
        result = rollup_fixed(points, start=T0, end=T0 + 4 * MINUTE, width=MINUTE)

        self.assertIsInstance(result, RollupResult)
        self.assertEqual([b.start for b in result.buckets], [T0 + i * MINUTE for i in range(4)])
        self.assertEqual([b.count for b in result.buckets], [3, 0, 1, 0])
        self.assertEqual(result.gap_count, 2)
        self.assertEqual(result.out_of_range, 0)

        first = result.buckets[0]
        self.assertEqual(first.end, T0 + MINUTE)
        self.assertEqual(first.total, 6.0)
        self.assertEqual((first.minimum, first.maximum, first.mean), (1.0, 3.0, 2.0))
        self.assertEqual((first.p50, first.p95), (2.0, 3.0))
        self.assertFalse(first.is_gap)

    def test_gap_bucket_shape(self) -> None:
        result = rollup_fixed([], start=T0, end=T0 + MINUTE, width=MINUTE)
        (gap,) = result.buckets
        self.assertTrue(gap.is_gap)
        self.assertEqual((gap.count, gap.total), (0, 0.0))
        self.assertEqual((gap.minimum, gap.maximum, gap.mean, gap.p50, gap.p95), (None,) * 5)

    def test_empty_input_yields_all_gaps(self) -> None:
        result = rollup_fixed([], start=T0, end=T0 + 3 * MINUTE, width=MINUTE)
        self.assertEqual(len(result.buckets), 3)
        self.assertEqual(result.gap_count, 3)

    def test_range_is_half_open(self) -> None:
        points = [at(-0.000001, 1), at(0, 2), at(60, 3), at(120, 4)]
        result = rollup_fixed(points, start=T0, end=T0 + 2 * MINUTE, width=MINUTE)
        self.assertEqual([b.count for b in result.buckets], [1, 1])
        self.assertEqual(result.buckets[0].total, 2.0)
        self.assertEqual(result.buckets[1].total, 3.0)
        self.assertEqual(result.out_of_range, 2)

    def test_output_independent_of_input_order(self) -> None:
        points = [at(5, 9), at(70, 1), at(1, 4), at(65, 8), at(30, 2)]
        kwargs = {"start": T0, "end": T0 + 2 * MINUTE, "width": MINUTE}
        self.assertEqual(rollup_fixed(points, **kwargs), rollup_fixed(list(reversed(points)), **kwargs))

    def test_accepts_generator_and_non_utc_bounds(self) -> None:
        tokyo = timezone(timedelta(hours=9))
        start = T0.astimezone(tokyo)
        result = rollup_fixed((p for p in [at(1, 1)]), start=start, end=start + MINUTE, width=MINUTE)
        self.assertEqual(result.buckets[0].start, T0)
        self.assertIs(result.buckets[0].start.tzinfo, UTC)
        self.assertEqual(result.buckets[0].count, 1)

    def test_invalid_parameters(self) -> None:
        cases = {
            "zero width": {"start": T0, "end": T0 + MINUTE, "width": timedelta(0)},
            "negative width": {"start": T0, "end": T0 + MINUTE, "width": -MINUTE},
            "width not timedelta": {"start": T0, "end": T0 + MINUTE, "width": 60},
            "end before start": {"start": T0 + MINUTE, "end": T0, "width": MINUTE},
            "empty range": {"start": T0, "end": T0, "width": MINUTE},
            "ragged range": {"start": T0, "end": T0 + timedelta(seconds=90), "width": MINUTE},
            "naive start": {"start": datetime(2026, 1, 1), "end": T0 + MINUTE, "width": MINUTE},
            "too many buckets": {"start": T0, "end": T0 + 3 * MINUTE, "width": MINUTE, "max_buckets": 2},
            "bad max_buckets": {"start": T0, "end": T0 + MINUTE, "width": MINUTE, "max_buckets": 0},
        }
        for name, kwargs in cases.items():
            with self.subTest(name), self.assertRaises(WindowRollupError):
                rollup_fixed([], **kwargs)

    def test_rejects_non_point_items(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "point 1 must be a MetricPoint"):
            rollup_fixed(
                [at(1, 1), {"timestamp": T0, "value": 1}],  # type: ignore[list-item]
                start=T0,
                end=T0 + MINUTE,
                width=MINUTE,
            )

    def test_max_buckets_boundary_is_inclusive(self) -> None:
        result = rollup_fixed([], start=T0, end=T0 + 2 * MINUTE, width=MINUTE, max_buckets=2)
        self.assertEqual(len(result.buckets), 2)


class TestRollupTumbling(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = rollup_tumbling([], width=MINUTE)
        self.assertEqual(result.buckets, ())
        self.assertEqual(result.gap_count, 0)

    def test_spans_data_and_fills_interior_gaps(self) -> None:
        points = [at(185, 4), at(5, 1), at(30, 2)]
        result = rollup_tumbling(points, width=MINUTE)
        self.assertEqual([b.start for b in result.buckets], [T0 + i * MINUTE for i in range(4)])
        self.assertEqual([b.count for b in result.buckets], [2, 0, 0, 1])
        self.assertEqual(result.gap_count, 2)
        self.assertEqual(result.buckets[-1].end, T0 + 4 * MINUTE)

    def test_windows_align_to_epoch(self) -> None:
        result = rollup_tumbling([at(7 * 60 + 30, 1)], width=timedelta(minutes=5))
        (bucket,) = result.buckets
        self.assertEqual(bucket.start, T0 + timedelta(minutes=5))
        self.assertEqual((bucket.start - EPOCH) % timedelta(minutes=5), timedelta(0))

    def test_custom_origin(self) -> None:
        origin = T0 + timedelta(seconds=30)
        result = rollup_tumbling([at(29, 1), at(30, 2)], width=MINUTE, origin=origin)
        self.assertEqual([b.start for b in result.buckets], [origin - MINUTE, origin])
        self.assertEqual([b.total for b in result.buckets], [1.0, 2.0])

    def test_points_before_origin_use_floor(self) -> None:
        result = rollup_tumbling([at(-1, 1)], width=MINUTE, origin=T0)
        self.assertEqual(result.buckets[0].start, T0 - MINUTE)

    def test_boundary_point_starts_new_window(self) -> None:
        result = rollup_tumbling([at(59.999999, 1), at(60, 2)], width=MINUTE)
        self.assertEqual([b.count for b in result.buckets], [1, 1])

    def test_percentiles_per_bucket(self) -> None:
        points = [at(i % 60, float(i + 1)) for i in range(20)]
        (bucket,) = rollup_tumbling(points, width=MINUTE).buckets
        self.assertEqual(bucket.count, 20)
        self.assertEqual((bucket.p50, bucket.p95), (10.0, 19.0))
        self.assertEqual(bucket.total, 210.0)

    def test_deterministic_across_orderings(self) -> None:
        points = [at(s, s / 10) for s in (3, 250, 61, 62, 0, 179)]
        expected = rollup_tumbling(points, width=MINUTE)
        self.assertEqual(rollup_tumbling(list(reversed(points)), width=MINUTE), expected)
        self.assertEqual(rollup_tumbling(sorted(points, key=lambda p: p.value), width=MINUTE), expected)

    def test_too_many_buckets(self) -> None:
        with self.assertRaisesRegex(WindowRollupError, "max_buckets"):
            rollup_tumbling([at(0, 1), at(600, 1)], width=MINUTE, max_buckets=10)
        result = rollup_tumbling([at(0, 1), at(600, 1)], width=MINUTE, max_buckets=11)
        self.assertEqual(len(result.buckets), 11)

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(WindowRollupError):
            rollup_tumbling([], width=timedelta(0))
        with self.assertRaises(WindowRollupError):
            rollup_tumbling([], width=MINUTE, origin=datetime(2026, 1, 1))
        with self.assertRaises(WindowRollupError):
            rollup_tumbling([], width=MINUTE, max_buckets=True)
        with self.assertRaises(WindowRollupError):
            rollup_tumbling([None], width=MINUTE)  # type: ignore[list-item]

    def test_parsed_records_round_trip(self) -> None:
        records = [
            {"timestamp": "2026-01-01T00:00:10+00:00", "value": 2},
            {"timestamp": "2026-01-01T01:01:00+01:00", "value": 6},
        ]
        result = rollup_tumbling(parse_records(records), width=MINUTE)
        self.assertEqual([(b.start, b.total) for b in result.buckets], [(T0, 2.0), (T0 + MINUTE, 6.0)])


if __name__ == "__main__":
    unittest.main()
