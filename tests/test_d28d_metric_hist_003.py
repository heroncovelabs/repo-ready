import json
import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_metric_hist_003 import (
    LatencyHistogram,
    build_histogram,
    histogram_from_json,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10, 50, 100)


class TestBuildHistogram(unittest.TestCase):
    def test_counts_samples_into_buckets(self) -> None:
        hist = build_histogram([1, 5, 20, 70, 99, 250], bounds=BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 50.0, 100.0))
        self.assertEqual(hist.counts, (2, 1, 2, 1))
        self.assertEqual(hist.total, 6)
        self.assertEqual(hist.sum, 445.0)
        self.assertEqual((hist.minimum, hist.maximum), (1.0, 250.0))

    def test_bound_values_are_upper_inclusive(self) -> None:
        hist = build_histogram([0, 10, 10.000001, 50, 100, 100.5], bounds=BOUNDS)
        self.assertEqual(hist.counts, (2, 2, 1, 1))

    def test_empty_samples(self) -> None:
        hist = build_histogram([], bounds=BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.total, 0)
        self.assertEqual(hist.sum, 0.0)
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)

    def test_order_independent(self) -> None:
        samples = [0.1, 0.2, 0.3, 1e-9, 42.0, 7.5]
        self.assertEqual(
            build_histogram(samples, bounds=BOUNDS),
            build_histogram(list(reversed(samples)), bounds=BOUNDS),
        )

    def test_accepts_generator(self) -> None:
        hist = build_histogram((x for x in (1, 2, 3)), bounds=[5])
        self.assertEqual(hist.counts, (3, 0))

    def test_bounds_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            build_histogram([1], BOUNDS)  # type: ignore[misc]

    def test_invalid_bounds_raise(self) -> None:
        for bad in ([], (10, 10), (50, 10), (0, 10), (-1, 10), (1, math.inf), (1, math.nan), (True,), ("10",), "10", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1], bounds=bad)  # type: ignore[arg-type]

    def test_malformed_samples_raise(self) -> None:
        for bad in (-0.001, math.nan, math.inf, "5", None, True, [5]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1, bad], bounds=BOUNDS)

    def test_histogram_is_frozen(self) -> None:
        hist = build_histogram([1], bounds=BOUNDS)
        with self.assertRaises(FrozenInstanceError):
            hist.total = 5  # type: ignore[misc]


class TestLatencyHistogramValidation(unittest.TestCase):
    def test_inconsistent_fields_raise(self) -> None:
        cases = [
            dict(counts=(1, 0, 0), total=1, sum=1.0, minimum=1.0, maximum=1.0),
            dict(counts=(1, 0, 0, -1), total=0, sum=0.0, minimum=None, maximum=None),
            dict(counts=(1, 0, 0, 0), total=2, sum=1.0, minimum=1.0, maximum=1.0),
            dict(counts=(1.0, 0, 0, 0), total=1, sum=1.0, minimum=1.0, maximum=1.0),
            dict(counts=(0, 0, 0, 0), total=0, sum=1.0, minimum=None, maximum=None),
            dict(counts=(2, 0, 0, 0), total=2, sum=3.0, minimum=2.0, maximum=1.0),
            dict(counts=(1, 0, 0, 0), total=1, sum=1.0, minimum=None, maximum=1.0),
        ]
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                LatencyHistogram(bounds=(10.0, 50.0, 100.0), **fields)  # type: ignore[arg-type]


class TestPercentile(unittest.TestCase):
    def test_interpolates_within_bucket(self) -> None:
        hist = LatencyHistogram(
            bounds=(10.0, 20.0, 30.0),
            counts=(0, 10, 0, 0),
            total=10,
            sum=150.0,
            minimum=10.5,
            maximum=20.0,
        )
        self.assertAlmostEqual(percentile(hist, 50), 15.25)
        self.assertAlmostEqual(percentile(hist, 90), 19.05)

    def test_spans_buckets(self) -> None:
        hist = build_histogram([5, 5, 30, 30], bounds=BOUNDS)
        self.assertAlmostEqual(percentile(hist, 25), 5 + (10 - 5) * 0.5)
        self.assertAlmostEqual(percentile(hist, 50), 10.0)
        self.assertAlmostEqual(percentile(hist, 75), 10 + (30 - 10) * 0.5)

    def test_extremes_are_min_and_max(self) -> None:
        hist = build_histogram([3, 12, 77, 400], bounds=BOUNDS)
        self.assertEqual(percentile(hist, 0), 3.0)
        self.assertEqual(percentile(hist, 100), 400.0)

    def test_overflow_bucket_uses_observed_max(self) -> None:
        hist = build_histogram([200, 400], bounds=BOUNDS)
        self.assertAlmostEqual(percentile(hist, 50), 300.0)

    def test_single_sample(self) -> None:
        hist = build_histogram([42], bounds=BOUNDS)
        for q in (0, 1, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 42.0)

    def test_monotonic_in_q(self) -> None:
        hist = build_histogram([1, 4, 9, 15, 33, 48, 61, 88, 120, 999], bounds=BOUNDS)
        values = [percentile(hist, q) for q in range(0, 101)]
        self.assertEqual(values, sorted(values))

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], bounds=BOUNDS), 50))

    def test_invalid_q_raises(self) -> None:
        hist = build_histogram([1], bounds=BOUNDS)
        for bad in (-1, 100.01, math.nan, "50", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percentile(hist, bad)  # type: ignore[arg-type]


class TestMergeHistograms(unittest.TestCase):
    def test_merge_equals_combined_build(self) -> None:
        left = [1, 20, 75]
        right = [9, 100, 500, 0]
        merged = merge_histograms(build_histogram(left, bounds=BOUNDS), build_histogram(right, bounds=BOUNDS))
        self.assertEqual(merged, build_histogram(left + right, bounds=BOUNDS))

    def test_merge_with_empty(self) -> None:
        hist = build_histogram([3, 60], bounds=BOUNDS)
        empty = build_histogram([], bounds=BOUNDS)
        self.assertEqual(merge_histograms(empty, hist, empty), hist)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_merge_single_and_order_independent(self) -> None:
        a = build_histogram([1, 2], bounds=BOUNDS)
        b = build_histogram([60], bounds=BOUNDS)
        c = build_histogram([700], bounds=BOUNDS)
        self.assertEqual(merge_histograms(a), a)
        self.assertEqual(merge_histograms(a, b, c), merge_histograms(c, a, b))

    def test_mismatched_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms(build_histogram([1], bounds=BOUNDS), build_histogram([1], bounds=(10, 50)))


class TestJsonExport(unittest.TestCase):
    def test_canonical_json(self) -> None:
        hist = build_histogram([1, 20, 250], bounds=BOUNDS)
        self.assertEqual(
            histogram_to_json(hist),
            '{"bounds":[10.0,50.0,100.0],"counts":[1,1,0,1],"max":250.0,"min":1.0,"sum":271.0,"total":3}',
        )

    def test_empty_json(self) -> None:
        document = json.loads(histogram_to_json(build_histogram([], bounds=[1])))
        self.assertEqual(
            document,
            {"bounds": [1.0], "counts": [0, 0], "max": None, "min": None, "sum": 0.0, "total": 0},
        )

    def test_round_trip(self) -> None:
        for samples in ([], [0], [0.25, 10, 49.5, 1000]):
            with self.subTest(samples=samples):
                hist = build_histogram(samples, bounds=BOUNDS)
                self.assertEqual(histogram_from_json(histogram_to_json(hist)), hist)

    def test_deterministic_across_input_order(self) -> None:
        samples = [0.1, 0.7, 13.3, 99.99, 101.0]
        self.assertEqual(
            histogram_to_json(build_histogram(samples, bounds=BOUNDS)),
            histogram_to_json(build_histogram(samples[::-1], bounds=BOUNDS)),
        )

    def test_malformed_json_raises(self) -> None:
        valid = json.loads(histogram_to_json(build_histogram([1, 20], bounds=BOUNDS)))
        cases = [
            "not json",
            "[]",
            json.dumps({k: v for k, v in valid.items() if k != "total"}),
            json.dumps({**valid, "extra": 1}),
            json.dumps({**valid, "bounds": "10,50,100"}),
            json.dumps({**valid, "counts": {"0": 1}}),
            json.dumps({**valid, "counts": [1, 1, 0]}),
            json.dumps({**valid, "total": 3}),
            json.dumps({**valid, "min": -1}),
            json.dumps({**valid, "sum": "21"}),
            json.dumps({**valid, "bounds": [50, 10, 100]}),
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                histogram_from_json(text)


if __name__ == "__main__":
    unittest.main()
