import json
import math
import unittest

from repo_ready.d28d_metric_hist_093 import (
    LatencyHistogram,
    build_histogram,
    empty_histogram,
    histogram_from_records,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
    validate_bounds,
)

BOUNDS = (10.0, 100.0, 1000.0)


class TestValidateBounds(unittest.TestCase):
    def test_accepts_increasing_numbers(self) -> None:
        self.assertEqual(validate_bounds([1, 2.5, 10]), (1.0, 2.5, 10.0))

    def test_rejects_invalid_bounds(self) -> None:
        for bad in ([], [5.0, 5.0], [10.0, 1.0], [0.0], [-1.0], [math.inf], [math.nan]):
            with self.subTest(bounds=bad):
                with self.assertRaises(ValueError):
                    validate_bounds(bad)

    def test_rejects_non_numeric_bounds(self) -> None:
        for bad in ("10", [True], ["1"], None, {1.0}):
            with self.subTest(bounds=bad):
                with self.assertRaises(TypeError):
                    validate_bounds(bad)  # type: ignore[arg-type]


class TestBuildHistogram(unittest.TestCase):
    def test_buckets_samples_with_inclusive_upper_bounds(self) -> None:
        hist = build_histogram([0.0, 10.0, 10.5, 100.0, 999.0, 1000.0, 1000.1], BOUNDS)
        self.assertEqual(hist.counts, (2, 2, 2, 1))
        self.assertEqual(hist.count, 7)
        self.assertEqual(hist.minimum, 0.0)
        self.assertEqual(hist.maximum, 1000.1)
        self.assertAlmostEqual(hist.total, 3119.6)

    def test_empty_samples(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist, empty_histogram(BOUNDS))
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)
        self.assertEqual(hist.total, 0.0)

    def test_order_independent(self) -> None:
        samples = [5.0, 250.0, 0.1, 42.0, 5000.0, 0.3]
        self.assertEqual(
            build_histogram(samples, BOUNDS),
            build_histogram(list(reversed(samples)), BOUNDS),
        )

    def test_accepts_generator(self) -> None:
        hist = build_histogram((float(v) for v in range(3)), BOUNDS)
        self.assertEqual(hist.counts, (3, 0, 0, 0))

    def test_rejects_invalid_samples(self) -> None:
        for bad in (-0.1, math.nan, math.inf, -math.inf):
            with self.subTest(sample=bad):
                with self.assertRaises(ValueError):
                    build_histogram([1.0, bad], BOUNDS)
        for bad in (True, "5", None, [1.0]):
            with self.subTest(sample=bad):
                with self.assertRaises(TypeError):
                    build_histogram([1.0, bad], BOUNDS)  # type: ignore[list-item]

    def test_rejects_non_iterable_samples(self) -> None:
        for bad in ("123", b"1", {"a": 1.0}):
            with self.subTest(samples=bad):
                with self.assertRaises(TypeError):
                    build_histogram(bad, BOUNDS)  # type: ignore[arg-type]


class TestHistogramFromRecords(unittest.TestCase):
    def test_skips_malformed_records(self) -> None:
        records = [
            {"latency_ms": 5},
            {"latency_ms": 50.0},
            {"latency_ms": -1},
            {"latency_ms": "fast"},
            {"latency_ms": True},
            {"latency_ms": math.nan},
            {"other": 1.0},
            "not a mapping",
            None,
        ]
        result = histogram_from_records(records, BOUNDS)
        self.assertEqual(result.skipped, 7)
        self.assertEqual(result.histogram.counts, (1, 1, 0, 0))

    def test_custom_key_and_empty_records(self) -> None:
        result = histogram_from_records([{"ms": 2000}], BOUNDS, key="ms")
        self.assertEqual(result.histogram.counts, (0, 0, 0, 1))
        self.assertEqual(result.skipped, 0)
        empty = histogram_from_records([], BOUNDS)
        self.assertEqual(empty.histogram.count, 0)
        self.assertEqual(empty.skipped, 0)

    def test_rejects_invalid_key(self) -> None:
        for bad in ("", None, 3):
            with self.subTest(key=bad):
                with self.assertRaises(ValueError):
                    histogram_from_records([], BOUNDS, key=bad)  # type: ignore[arg-type]


class TestPercentile(unittest.TestCase):
    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(empty_histogram(BOUNDS), 50))

    def test_interpolates_within_bucket(self) -> None:
        hist = LatencyHistogram(
            bounds=BOUNDS, counts=(0, 4, 0, 0), total=200.0, minimum=10.0, maximum=100.0
        )
        self.assertAlmostEqual(percentile(hist, 50), 55.0)
        self.assertAlmostEqual(percentile(hist, 25), 32.5)

    def test_extremes_return_observed_min_and_max(self) -> None:
        hist = build_histogram([3.0, 20.0, 400.0, 1500.0], BOUNDS)
        self.assertEqual(percentile(hist, 0), 3.0)
        self.assertEqual(percentile(hist, 100), 1500.0)

    def test_overflow_bucket_interpolates_to_maximum(self) -> None:
        hist = build_histogram([2000.0, 3000.0], BOUNDS)
        self.assertAlmostEqual(percentile(hist, 50), 2000.0 + (3000.0 - 2000.0) * 0.5)

    def test_single_sample(self) -> None:
        hist = build_histogram([42.0], BOUNDS)
        for q in (0, 1, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 42.0)

    def test_monotonic_in_q(self) -> None:
        hist = build_histogram([1.0, 5.0, 15.0, 80.0, 120.0, 900.0, 4000.0], BOUNDS)
        values = [percentile(hist, q) for q in range(0, 101, 5)]
        self.assertEqual(values, sorted(values))

    def test_rejects_invalid_q(self) -> None:
        hist = build_histogram([1.0], BOUNDS)
        for bad in (-1, 100.1, math.nan, math.inf, True, "50", None):
            with self.subTest(q=bad):
                with self.assertRaises(ValueError):
                    percentile(hist, bad)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_merge_matches_combined_build(self) -> None:
        left = [1.0, 20.0, 300.0]
        right = [5.0, 5000.0]
        merged = merge_histograms(build_histogram(left, BOUNDS), build_histogram(right, BOUNDS))
        self.assertEqual(merged, build_histogram(left + right, BOUNDS))

    def test_merge_is_commutative(self) -> None:
        a = build_histogram([1.0, 2.0], BOUNDS)
        b = build_histogram([200.0], BOUNDS)
        self.assertEqual(merge_histograms(a, b), merge_histograms(b, a))

    def test_merge_with_empty(self) -> None:
        a = build_histogram([7.0, 70.0], BOUNDS)
        empty = empty_histogram(BOUNDS)
        self.assertEqual(merge_histograms(a, empty), a)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_rejects_mismatched_bounds(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms(empty_histogram(BOUNDS), empty_histogram((10.0, 100.0)))


class TestJsonExport(unittest.TestCase):
    def test_dict_shape(self) -> None:
        hist = build_histogram([5.0, 2000.0], (10.0, 100.0))
        self.assertEqual(
            histogram_to_dict(hist),
            {
                "buckets": [
                    {"le": 10.0, "count": 1},
                    {"le": 100.0, "count": 0},
                    {"le": "+Inf", "count": 1},
                ],
                "count": 2,
                "max": 2000.0,
                "min": 5.0,
                "sum": 2005.0,
                "variant": "d28d-093",
            },
        )

    def test_json_is_canonical_and_deterministic(self) -> None:
        hist = build_histogram([5.0, 2000.0], (10.0, 100.0))
        text = histogram_to_json(hist)
        self.assertEqual(text, histogram_to_json(build_histogram([2000.0, 5.0], (10.0, 100.0))))
        self.assertEqual(
            text,
            '{"buckets":[{"count":1,"le":10.0},{"count":0,"le":100.0},'
            '{"count":1,"le":"+Inf"}],"count":2,"max":2000.0,"min":5.0,'
            '"sum":2005.0,"variant":"d28d-093"}',
        )

    def test_empty_histogram_json(self) -> None:
        data = json.loads(histogram_to_json(empty_histogram((1.0,))))
        self.assertIsNone(data["min"])
        self.assertIsNone(data["max"])
        self.assertEqual(data["count"], 0)
        self.assertEqual([b["count"] for b in data["buckets"]], [0, 0])


if __name__ == "__main__":
    unittest.main()
