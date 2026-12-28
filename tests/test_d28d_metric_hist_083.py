import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_metric_hist_083 import (
    LatencyHistogram,
    build_histogram,
    histogram_from_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10, 20, 50)
SAMPLES = [5, 15, 15, 30]


class TestBuildHistogram(unittest.TestCase):
    def test_counts_samples_into_buckets(self) -> None:
        hist = build_histogram(SAMPLES + [75], BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 20.0, 50.0))
        self.assertEqual(hist.counts, (1, 2, 1, 1))
        self.assertEqual(hist.count, 5)
        self.assertEqual(hist.sum, 140.0)
        self.assertEqual((hist.min, hist.max), (5.0, 75.0))

    def test_upper_bound_is_inclusive(self) -> None:
        hist = build_histogram([0, 10, 10.0001, 20, 50, 50.5], BOUNDS)
        self.assertEqual(hist.counts, (2, 2, 1, 1))

    def test_empty_input(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertEqual(hist.sum, 0.0)
        self.assertIsNone(hist.min)
        self.assertIsNone(hist.max)

    def test_order_independent_and_accepts_generators(self) -> None:
        samples = [0.1, 0.2, 0.3, 12.5, 49.9, 1e6]
        forward = build_histogram(samples, BOUNDS)
        backward = build_histogram(reversed(samples), list(BOUNDS))
        self.assertEqual(forward, backward)
        self.assertEqual(build_histogram((s for s in samples), BOUNDS), forward)

    def test_invalid_samples_raise(self) -> None:
        for bad in (-1, float("nan"), float("inf"), "5", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1, bad], BOUNDS)

    def test_invalid_bounds_raise(self) -> None:
        for bad in ((), (0, 10), (10, 10), (20, 10), (-5, 10), (1, float("inf")), (1, "2"), (True,), "10", 10):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1], bad)  # type: ignore[arg-type]

    def test_histogram_is_frozen(self) -> None:
        hist = build_histogram(SAMPLES, BOUNDS)
        with self.assertRaises(FrozenInstanceError):
            hist.count = 0  # type: ignore[misc]


class TestLatencyHistogramValidation(unittest.TestCase):
    def test_rejects_inconsistent_fields(self) -> None:
        good = {"bounds": (10.0,), "counts": (1, 0), "count": 1, "sum": 5.0, "min": 5.0, "max": 5.0}
        for override in (
            {"counts": (1,)},
            {"counts": (-1, 2)},
            {"counts": (1.0, 0)},
            {"count": 2},
            {"count": True},
            {"sum": -1.0},
            {"min": None},
            {"min": 6.0},
            {"min": 15.0, "max": 15.0},
            {"bounds": [10.0]},
            {"counts": (0, 0), "count": 0, "sum": 5.0, "min": None, "max": None},
            {"counts": (0, 0), "count": 0, "sum": 0.0},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                LatencyHistogram(**{**good, **override})  # type: ignore[arg-type]


class TestPercentile(unittest.TestCase):
    def setUp(self) -> None:
        self.hist = build_histogram(SAMPLES, BOUNDS)

    def test_interpolates_within_buckets(self) -> None:
        self.assertEqual(percentile(self.hist, 25), 10.0)
        self.assertEqual(percentile(self.hist, 50), 15.0)
        self.assertAlmostEqual(percentile(self.hist, 90), 26.0)  # type: ignore[arg-type]

    def test_extremes_are_observed_min_and_max(self) -> None:
        self.assertEqual(percentile(self.hist, 0), 5.0)
        self.assertEqual(percentile(self.hist, 100), 30.0)

    def test_overflow_bucket_uses_max(self) -> None:
        hist = build_histogram([60, 100], BOUNDS)
        self.assertEqual(percentile(hist, 50), 80.0)
        self.assertEqual(percentile(hist, 100), 100.0)

    def test_single_sample(self) -> None:
        hist = build_histogram([7], BOUNDS)
        for q in (0, 1, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 7.0)

    def test_monotonic(self) -> None:
        hist = build_histogram([1, 3, 8, 12, 19, 25, 44, 90, 120], BOUNDS)
        values = [percentile(hist, q) for q in range(101)]
        self.assertEqual(values, sorted(values))  # type: ignore[type-var]

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_invalid_q_raises(self) -> None:
        for bad in (-0.1, 100.1, float("nan"), "50", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percentile(self.hist, bad)  # type: ignore[arg-type]


class TestMergeHistograms(unittest.TestCase):
    def test_merge_equals_building_from_all_samples(self) -> None:
        left = build_histogram([5, 15], BOUNDS)
        right = build_histogram([15, 30, 75], BOUNDS)
        self.assertEqual(merge_histograms(left, right), build_histogram([5, 15, 15, 30, 75], BOUNDS))

    def test_merge_is_order_independent(self) -> None:
        parts = [build_histogram(chunk, BOUNDS) for chunk in ([1.5], [40, 2], [], [99])]
        self.assertEqual(merge_histograms(*parts), merge_histograms(*reversed(parts)))

    def test_merge_with_empty_histograms(self) -> None:
        empty = build_histogram([], BOUNDS)
        hist = build_histogram(SAMPLES, BOUNDS)
        self.assertEqual(merge_histograms(empty, hist, empty), hist)
        self.assertEqual(merge_histograms(empty, empty), empty)
        self.assertEqual(merge_histograms(hist), hist)

    def test_invalid_merges_raise(self) -> None:
        hist = build_histogram(SAMPLES, BOUNDS)
        with self.assertRaises(ValueError):
            merge_histograms()
        with self.assertRaises(ValueError):
            merge_histograms(hist, build_histogram(SAMPLES, (10, 20)))
        with self.assertRaises(TypeError):
            merge_histograms(hist, {"counts": [1]})  # type: ignore[arg-type]


class TestJsonExport(unittest.TestCase):
    def test_exports_sorted_deterministic_json(self) -> None:
        text = histogram_to_json(build_histogram(SAMPLES, BOUNDS), percentiles=(50, 87.5))
        self.assertEqual(
            text,
            '{"bounds": [10.0, 20.0, 50.0], "count": 4, "counts": [1, 2, 1, 0], '
            '"max": 30.0, "min": 5.0, "percentiles": {"p50": 15.0, "p87.5": 25.0}, "sum": 65.0}',
        )
        self.assertEqual(text, histogram_to_json(build_histogram(SAMPLES[::-1], BOUNDS), percentiles=(50, 87.5)))

    def test_default_percentiles_and_empty_histogram(self) -> None:
        document = json.loads(histogram_to_json(build_histogram([], BOUNDS)))
        self.assertEqual(document["percentiles"], {"p50": None, "p90": None, "p99": None})
        self.assertIsNone(document["min"])

    def test_invalid_percentile_raises(self) -> None:
        with self.assertRaises(ValueError):
            histogram_to_json(build_histogram(SAMPLES, BOUNDS), percentiles=(101,))

    def test_round_trip(self) -> None:
        for samples in (SAMPLES + [75], []):
            with self.subTest(samples=samples):
                hist = build_histogram(samples, BOUNDS)
                self.assertEqual(histogram_from_dict(json.loads(histogram_to_json(hist))), hist)

    def test_malformed_records_raise(self) -> None:
        good = json.loads(histogram_to_json(build_histogram(SAMPLES, BOUNDS)))
        del good["percentiles"]
        self.assertEqual(histogram_from_dict(good), build_histogram(SAMPLES, BOUNDS))
        bad_records = [
            [],
            {**good, "extra": 1},
            {key: value for key, value in good.items() if key != "sum"},
            {**good, "bounds": "10,20,50"},
            {**good, "counts": (1, 2, 1, 0)},
            {**good, "counts": [1, 2, 1]},
            {**good, "counts": [1, 2, "1", 0]},
            {**good, "count": "4"},
            {**good, "sum": None},
            {**good, "min": "5"},
            {**good, "max": 3.0},
            {**good, "bounds": [10, 5, 50]},
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(ValueError):
                histogram_from_dict(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
