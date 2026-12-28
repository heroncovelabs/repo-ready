import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_105 import (
    UNIX_EPOCH,
    MetricSample,
    WindowRollupError,
    fixed_window_rollup,
    parse_samples,
    percentile,
    tumbling_window_rollup,
)

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)


def rec(offset_s: float, value: float) -> dict:
    return {"timestamp": T0 + timedelta(seconds=offset_s), "value": value}


class TestParseSamples(unittest.TestCase):
    def test_accepts_all_timestamp_forms(self) -> None:
        epoch_s = T0.timestamp()
        samples = parse_samples(
            [
                {"timestamp": T0, "value": 1},
                {"timestamp": "2024-01-01T00:00:00Z", "value": 2.5},
                {"timestamp": "2024-01-01T02:00:00+02:00", "value": 3},
                {"timestamp": epoch_s, "value": 4},
                {"timestamp": int(epoch_s), "value": 5},
            ]
        )
        self.assertEqual([s.timestamp for s in samples], [T0] * 5)
        self.assertEqual([s.value for s in samples], [1.0, 2.5, 3.0, 4.0, 5.0])
        self.assertTrue(all(s.timestamp.tzinfo == timezone.utc for s in samples))

    def test_converts_non_utc_datetime(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        local = datetime(2024, 1, 1, 5, tzinfo=plus_five)
        (sample,) = parse_samples([{"timestamp": local, "value": 0}])
        self.assertEqual(sample, MetricSample(timestamp=T0, value=0.0))

    def test_empty(self) -> None:
        self.assertEqual(parse_samples([]), ())

    def test_malformed_records(self) -> None:
        cases = {
            "not mapping": ["oops"],
            "missing value": [{"timestamp": T0}],
            "missing timestamp": [{"value": 1}],
            "naive datetime": [{"timestamp": datetime(2024, 1, 1), "value": 1}],
            "naive string": [{"timestamp": "2024-01-01T00:00:00", "value": 1}],
            "bad string": [{"timestamp": "yesterday", "value": 1}],
            "bool timestamp": [{"timestamp": True, "value": 1}],
            "nan timestamp": [{"timestamp": float("nan"), "value": 1}],
            "huge timestamp": [{"timestamp": 10**20, "value": 1}],
            "list timestamp": [{"timestamp": [], "value": 1}],
            "string value": [{"timestamp": T0, "value": "1"}],
            "bool value": [{"timestamp": T0, "value": False}],
            "none value": [{"timestamp": T0, "value": None}],
            "inf value": [{"timestamp": T0, "value": float("inf")}],
            "nan value": [{"timestamp": T0, "value": float("nan")}],
            "huge int value": [{"timestamp": T0, "value": 10**400}],
        }
        for name, records in cases.items():
            with self.subTest(name), self.assertRaises(WindowRollupError):
                parse_samples(records)

    def test_error_names_index_without_echoing_value(self) -> None:
        with self.assertRaises(WindowRollupError) as ctx:
            parse_samples([rec(0, 1), {"timestamp": "hunter2", "value": 1}])
        self.assertIn("record 1", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_non_iterable_of_mappings(self) -> None:
        for bad in ("abc", b"abc", {"timestamp": T0, "value": 1}):
            with self.subTest(bad=bad), self.assertRaises(WindowRollupError):
                parse_samples(bad)


class TestPercentile(unittest.TestCase):
    def test_interpolation(self) -> None:
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 100), 4.0)
        self.assertEqual(percentile(values, 50), 2.5)
        self.assertAlmostEqual(percentile(values, 95), 3.85)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_invalid(self) -> None:
        with self.assertRaises(WindowRollupError):
            percentile([], 50)
        for q in (-1, 101, True, "50", float("nan")):
            with self.subTest(q=q), self.assertRaises(WindowRollupError):
                percentile([1.0], q)


class TestFixedWindowRollup(unittest.TestCase):
    def test_happy_path_with_gap_filling(self) -> None:
        records = [rec(10, 1), rec(20, 3), rec(50, 2), rec(150, 10)]
        result = fixed_window_rollup(records, start=T0, end=T0 + 4 * MINUTE, width=MINUTE)
        self.assertEqual(result.dropped, 0)
        self.assertEqual(len(result.buckets), 4)
        self.assertEqual(
            [b.start for b in result.buckets], [T0 + i * MINUTE for i in range(4)]
        )
        self.assertEqual(
            [b.end for b in result.buckets], [T0 + i * MINUTE for i in range(1, 5)]
        )

        first, second, third, fourth = result.buckets
        self.assertEqual(first.count, 3)
        self.assertEqual(first.total, 6.0)
        self.assertEqual(first.minimum, 1.0)
        self.assertEqual(first.maximum, 3.0)
        self.assertEqual(first.mean, 2.0)
        self.assertEqual(first.p50, 2.0)
        self.assertAlmostEqual(first.p95, 2.9)
        self.assertFalse(first.is_gap)

        self.assertTrue(second.is_gap)
        self.assertEqual((second.count, second.total), (0, 0.0))
        stats = (second.minimum, second.maximum, second.mean, second.p50, second.p95)
        self.assertEqual(stats, (None,) * 5)
        self.assertEqual((third.count, third.p50, third.p95), (1, 10.0, 10.0))
        self.assertTrue(fourth.is_gap)

    def test_boundaries_are_half_open_and_out_of_range_dropped(self) -> None:
        records = [rec(-1, 100), rec(0, 1), rec(59.999, 2), rec(60, 3), rec(120, 200)]
        result = fixed_window_rollup(records, start=T0, end=T0 + 2 * MINUTE, width=MINUTE)
        self.assertEqual(result.dropped, 2)
        self.assertEqual([b.count for b in result.buckets], [2, 1])
        self.assertEqual([b.total for b in result.buckets], [3.0, 3.0])

    def test_empty_input_fills_every_window(self) -> None:
        result = fixed_window_rollup([], start=T0, end=T0 + 3 * MINUTE, width=MINUTE)
        self.assertEqual(result.dropped, 0)
        self.assertEqual(len(result.buckets), 3)
        self.assertTrue(all(b.is_gap for b in result.buckets))

    def test_output_independent_of_input_order(self) -> None:
        records = [rec(s, v) for s, v in [(5, 9), (65, 1), (10, 4), (70, 7), (15, 2)]]
        kwargs = {"start": T0, "end": T0 + 2 * MINUTE, "width": MINUTE}
        self.assertEqual(
            fixed_window_rollup(records, **kwargs),
            fixed_window_rollup(list(reversed(records)), **kwargs),
        )

    def test_non_utc_bounds_are_normalised(self) -> None:
        minus_three = timezone(timedelta(hours=-3))
        start = T0.astimezone(minus_three)
        result = fixed_window_rollup([rec(1, 1)], start=start, end=start + MINUTE, width=MINUTE)
        self.assertEqual(result.buckets[0].start, T0)
        self.assertEqual(result.buckets[0].start.tzinfo, timezone.utc)

    def test_invalid_parameters(self) -> None:
        end = T0 + 2 * MINUTE
        cases = {
            "naive start": {"start": datetime(2024, 1, 1), "end": end, "width": MINUTE},
            "naive end": {"start": T0, "end": datetime(2024, 1, 1, 0, 2), "width": MINUTE},
            "string start": {"start": "2024-01-01T00:00:00Z", "end": end, "width": MINUTE},
            "end before start": {"start": end, "end": T0, "width": MINUTE},
            "empty range": {"start": T0, "end": T0, "width": MINUTE},
            "zero width": {"start": T0, "end": end, "width": timedelta(0)},
            "negative width": {"start": T0, "end": end, "width": -MINUTE},
            "numeric width": {"start": T0, "end": end, "width": 60},
            "uneven span": {"start": T0, "end": end, "width": timedelta(seconds=50)},
        }
        for name, kwargs in cases.items():
            with self.subTest(name), self.assertRaises(WindowRollupError):
                fixed_window_rollup([], **kwargs)

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(WindowRollupError):
            fixed_window_rollup(
                [rec(0, 1), {"timestamp": T0}], start=T0, end=T0 + MINUTE, width=MINUTE
            )


class TestTumblingWindowRollup(unittest.TestCase):
    def test_aligned_to_epoch_with_gap_filling(self) -> None:
        records = [rec(30, 1), rec(45, 5), rec(200, 2)]
        result = tumbling_window_rollup(records, width=MINUTE)
        self.assertEqual(result.dropped, 0)
        self.assertEqual(
            [b.start for b in result.buckets], [T0, T0 + MINUTE, T0 + 2 * MINUTE, T0 + 3 * MINUTE]
        )
        self.assertEqual([b.count for b in result.buckets], [2, 0, 0, 1])
        self.assertEqual(result.buckets[0].p50, 3.0)
        self.assertAlmostEqual(result.buckets[0].p95, 4.8)
        self.assertEqual(result.buckets[-1].end, T0 + 4 * MINUTE)

    def test_custom_origin(self) -> None:
        origin = T0 + timedelta(seconds=20)
        result = tumbling_window_rollup([rec(10, 1), rec(30, 2)], width=MINUTE, origin=origin)
        self.assertEqual([b.start for b in result.buckets], [origin - MINUTE, origin])
        self.assertEqual([b.count for b in result.buckets], [1, 1])

    def test_samples_before_epoch(self) -> None:
        records = [{"timestamp": -30, "value": 1}, {"timestamp": 30, "value": 2}]
        result = tumbling_window_rollup(records, width=MINUTE)
        self.assertEqual([b.start for b in result.buckets], [UNIX_EPOCH - MINUTE, UNIX_EPOCH])

    def test_sample_on_boundary_starts_new_window(self) -> None:
        result = tumbling_window_rollup([rec(0, 1), rec(60, 2)], width=MINUTE)
        self.assertEqual([b.count for b in result.buckets], [1, 1])

    def test_empty_input(self) -> None:
        result = tumbling_window_rollup([], width=MINUTE)
        self.assertEqual(result.buckets, ())
        self.assertEqual(result.dropped, 0)

    def test_output_independent_of_input_order(self) -> None:
        records = [rec(s, v) for s, v in [(300, 3), (5, 1), (61, 8), (2, 6)]]
        self.assertEqual(
            tumbling_window_rollup(records, width=MINUTE),
            tumbling_window_rollup(list(reversed(records)), width=MINUTE),
        )

    def test_invalid_parameters(self) -> None:
        for width in (timedelta(0), -MINUTE, 60, None):
            with self.subTest(width=width), self.assertRaises(WindowRollupError):
                tumbling_window_rollup([rec(0, 1)], width=width)
        with self.assertRaises(WindowRollupError):
            tumbling_window_rollup([rec(0, 1)], width=MINUTE, origin=datetime(2024, 1, 1))

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(WindowRollupError):
            tumbling_window_rollup([rec(0, 1), {"timestamp": T0, "value": "x"}], width=MINUTE)


if __name__ == "__main__":
    unittest.main()
