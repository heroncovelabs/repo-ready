import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_metric_hist_123 import (
    LatencyHistogram,
    build_histogram,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10, 50, 100)


class TestBuildHistogram(unittest.TestCase):
    def test_counts_samples_per_bucket(self) -> None:
        hist = build_histogram([5, 20, 30, 75, 250], BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 50.0, 100.0))
        self.assertEqual(hist.counts, (1, 2, 1, 1))
        self.assertEqual(hist.count, 5)
        self.assertEqual(hist.total, 380.0)
        self.assertEqual((hist.minimum, hist.maximum), (5.0, 250.0))

    def test_bucket_upper_bounds_are_inclusive(self) -> None:
        hist = build_histogram([0, 10, 50, 100, 100.0001], BOUNDS)
        self.assertEqual(hist.counts, (2, 1, 1, 1))

    def test_empty_samples(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertEqual(hist.total, 0.0)
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)

    def test_accepts_generator_and_is_order_independent(self) -> None:
        samples = [42, 7, 99, 7, 300]
        forward = build_histogram((s for s in samples), BOUNDS)
        backward = build_histogram(reversed(samples), BOUNDS)
        self.assertEqual(forward, backward)

    def test_float_total_is_order_independent(self) -> None:
        samples = [0.1, 1e16, 0.2, -0.0, 3.3]
        self.assertEqual(
            build_histogram(samples, BOUNDS).total,
            build_histogram(reversed(samples), BOUNDS).total,
        )

    def test_histogram_is_frozen(self) -> None:
        hist = build_histogram([1], BOUNDS)
        with self.assertRaises(FrozenInstanceError):
            hist.counts = (0, 0, 0, 0)  # type: ignore[misc]

    def test_rejects_malformed_samples(self) -> None:
        for bad in ("12", None, True, [1], {"latency_ms": 3}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_histogram([1, bad], BOUNDS)
        for bad in (-1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([bad], BOUNDS)

    def test_error_names_offending_sample_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "sample 2"):
            build_histogram([1, 2, -3], BOUNDS)

    def test_rejects_invalid_bounds(self) -> None:
        for bad in ([], [0, 10], [10, 10], [50, 10], [10, float("inf")], [-5, 10]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1], bad)
        for bad in ("10", [10, "50"], [True, 5]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_histogram([1], bad)


class TestLatencyHistogramValidation(unittest.TestCase):
    def test_rejects_wrong_count_length(self) -> None:
        with self.assertRaises(ValueError):
            LatencyHistogram((10.0,), (1,), 1.0, 1.0, 1.0)

    def test_rejects_negative_or_non_integer_counts(self) -> None:
        for counts in ((-1, 0), (1.5, 0), (True, 0)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                LatencyHistogram((10.0,), counts, 1.0, 1.0, 1.0)  # type: ignore[arg-type]

    def test_rejects_inconsistent_summary(self) -> None:
        with self.assertRaises(ValueError):
            LatencyHistogram((10.0,), (0, 0), 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            LatencyHistogram((10.0,), (1, 0), 1.0, None, None)
        with self.assertRaises(ValueError):
            LatencyHistogram((10.0,), (2, 0), 3.0, 2.0, 1.0)


class TestPercentile(unittest.TestCase):
    def test_interpolates_within_bucket(self) -> None:
        hist = build_histogram([20, 30, 40, 50], [10, 50])
        # All samples sit in (10, 50]; the lower edge is clamped to min=20.
        self.assertEqual(percentile(hist, 50), 35.0)
        self.assertEqual(percentile(hist, 25), 27.5)

    def test_crosses_buckets(self) -> None:
        hist = build_histogram([2, 4, 6, 8, 20, 40], [10, 50])
        # Rank 3 of 6 lands in [2, 10]; rank 4.5 lands in (10, 40].
        self.assertEqual(percentile(hist, 50), 8.0)
        self.assertEqual(percentile(hist, 75), 17.5)

    def test_extremes_match_observed_range(self) -> None:
        hist = build_histogram([3, 12, 400], BOUNDS)
        self.assertEqual(percentile(hist, 0), 3.0)
        self.assertEqual(percentile(hist, 100), 400.0)

    def test_overflow_bucket_uses_observed_maximum(self) -> None:
        hist = build_histogram([200, 400], BOUNDS)
        self.assertEqual(percentile(hist, 50), 300.0)

    def test_single_sample(self) -> None:
        hist = build_histogram([42], BOUNDS)
        for p in (0, 1, 50, 99.9, 100):
            with self.subTest(p=p):
                self.assertEqual(percentile(hist, p), 42.0)

    def test_monotonic_in_p(self) -> None:
        hist = build_histogram([1, 8, 15, 33, 47, 60, 95, 120, 500], BOUNDS)
        values = [percentile(hist, p) for p in range(101)]
        self.assertEqual(values, sorted(values))

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_rejects_invalid_percentile(self) -> None:
        hist = build_histogram([1], BOUNDS)
        for bad in (-0.1, 100.1, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percentile(hist, bad)
        for bad in ("50", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                percentile(hist, bad)  # type: ignore[arg-type]


class TestMergeHistograms(unittest.TestCase):
    def test_merge_equals_building_from_all_samples(self) -> None:
        a = [1, 15, 70]
        b = [9, 99, 1000]
        merged = merge_histograms([build_histogram(a, BOUNDS), build_histogram(b, BOUNDS)])
        self.assertEqual(merged, build_histogram(a + b, BOUNDS))

    def test_merge_with_empty_histogram(self) -> None:
        full = build_histogram([4, 60], BOUNDS)
        empty = build_histogram([], BOUNDS)
        self.assertEqual(merge_histograms([empty, full, empty]), full)
        self.assertEqual(merge_histograms([empty, empty]), empty)

    def test_merge_is_order_independent(self) -> None:
        parts = [build_histogram(s, BOUNDS) for s in ([1, 2], [30], [500, 75])]
        self.assertEqual(merge_histograms(parts), merge_histograms(reversed(parts)))

    def test_rejects_mismatched_bounds(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms([build_histogram([1], [10]), build_histogram([1], [20])])

    def test_rejects_empty_input_and_wrong_types(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms([])
        with self.assertRaises(TypeError):
            merge_histograms([{"counts": [1]}])  # type: ignore[list-item]


class TestJsonExport(unittest.TestCase):
    def test_dict_layout(self) -> None:
        hist = build_histogram([5, 20, 250], BOUNDS)
        self.assertEqual(
            histogram_to_dict(hist),
            {
                "buckets": [
                    {"le": 10.0, "count": 1},
                    {"le": 50.0, "count": 1},
                    {"le": 100.0, "count": 0},
                    {"le": "+Inf", "count": 1},
                ],
                "count": 3,
                "max": 250.0,
                "min": 5.0,
                "sum": 275.0,
            },
        )

    def test_json_is_canonical(self) -> None:
        hist = build_histogram([5, 20], [10, 50])
        self.assertEqual(
            histogram_to_json(hist),
            '{"buckets":[{"count":1,"le":10.0},{"count":1,"le":50.0},'
            '{"count":0,"le":"+Inf"}],"count":2,"max":20.0,"min":5.0,"sum":25.0}',
        )

    def test_empty_histogram_round_trips(self) -> None:
        payload = json.loads(histogram_to_json(build_histogram([], [10])))
        self.assertEqual(payload["count"], 0)
        self.assertIsNone(payload["min"])
        self.assertIsNone(payload["max"])
        self.assertEqual(payload["sum"], 0.0)

    def test_export_is_deterministic(self) -> None:
        first = histogram_to_json(build_histogram([3, 1, 2], BOUNDS))
        second = histogram_to_json(build_histogram([2, 3, 1], BOUNDS))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
