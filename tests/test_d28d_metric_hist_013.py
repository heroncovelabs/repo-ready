import json
import math
import re
import unittest

from repo_ready.d28d_metric_hist_013 import (
    Histogram,
    build_histogram,
    histogram_from_records,
    merge_histograms,
    percentile,
    to_dict,
    to_json,
)

BOUNDS = (10, 20, 50)
SAMPLES = [5, 10, 15, 20, 30, 100]


class TestBuildHistogram(unittest.TestCase):
    def test_buckets_are_upper_inclusive_with_overflow(self) -> None:
        hist = build_histogram(SAMPLES, BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 20.0, 50.0))
        self.assertEqual(hist.counts, (2, 2, 1, 1))
        self.assertEqual(hist.count, 6)
        self.assertEqual(hist.total, 180.0)
        self.assertEqual(hist.minimum, 5.0)
        self.assertEqual(hist.maximum, 100.0)
        self.assertEqual(hist.mean, 30.0)

    def test_empty_samples(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)
        self.assertIsNone(hist.mean)

    def test_zero_and_boundary_values(self) -> None:
        hist = build_histogram([0, 10, 10.000001, 50, 50.5], BOUNDS)
        self.assertEqual(hist.counts, (2, 1, 1, 1))

    def test_sample_order_does_not_matter(self) -> None:
        forward = build_histogram(SAMPLES, BOUNDS)
        backward = build_histogram(reversed(SAMPLES), BOUNDS)
        self.assertEqual(forward, backward)
        self.assertEqual(to_json(forward), to_json(backward))

    def test_accepts_generator(self) -> None:
        hist = build_histogram((x for x in SAMPLES), BOUNDS)
        self.assertEqual(hist.count, 6)

    def test_invalid_samples(self) -> None:
        for bad in (-1, math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1, bad], BOUNDS)
        for bad in ("5", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_histogram([bad], BOUNDS)
        with self.assertRaises(TypeError):
            build_histogram("123", BOUNDS)

    def test_invalid_bounds(self) -> None:
        for bad in ([], [0, 1], [-1, 2], [1, 1], [2, 1], [1, math.inf], [1, math.nan]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1], bad)
        for bad in ("10", [1, "2"], [True], None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_histogram([1], bad)


class TestHistogramValidation(unittest.TestCase):
    def test_wrong_counts_length(self) -> None:
        with self.assertRaises(ValueError):
            Histogram((10.0,), (1,), 1.0, 1.0, 1.0)

    def test_negative_or_non_int_counts(self) -> None:
        for counts in ((-1, 0), (1.5, 0), (True, 0)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                Histogram((10.0,), counts, 1.0, 1.0, 1.0)

    def test_empty_with_stats_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Histogram((10.0,), (0, 0), 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            Histogram((10.0,), (0, 0), 5.0)

    def test_non_empty_requires_consistent_min_max(self) -> None:
        with self.assertRaises(ValueError):
            Histogram((10.0,), (1, 0), 1.0)
        with self.assertRaises(ValueError):
            Histogram((10.0,), (1, 0), 1.0, 5.0, 2.0)
        with self.assertRaises(ValueError):
            Histogram((10.0,), (1, 0), 20.0, 20.0, 20.0)
        with self.assertRaises(ValueError):
            Histogram((10.0,), (1, 0), -1.0, 1.0, 1.0)


class TestPercentile(unittest.TestCase):
    def setUp(self) -> None:
        self.hist = build_histogram(SAMPLES, BOUNDS)

    def test_interpolation(self) -> None:
        self.assertEqual(percentile(self.hist, 0), 5.0)
        self.assertAlmostEqual(percentile(self.hist, 25), 8.75)
        self.assertAlmostEqual(percentile(self.hist, 50), 15.0)
        self.assertAlmostEqual(percentile(self.hist, 100), 100.0)

    def test_overflow_bucket_uses_observed_maximum(self) -> None:
        hist = build_histogram([60, 80], BOUNDS)
        self.assertAlmostEqual(percentile(hist, 50), 70.0)
        self.assertAlmostEqual(percentile(hist, 100), 80.0)

    def test_results_stay_within_observed_range(self) -> None:
        hist = build_histogram([12, 13, 14], BOUNDS)
        for q in range(0, 101, 5):
            value = percentile(hist, q)
            with self.subTest(q=q):
                self.assertGreaterEqual(value, 12.0)
                self.assertLessEqual(value, 14.0)

    def test_monotonic_in_q(self) -> None:
        values = [percentile(self.hist, q) for q in range(101)]
        self.assertEqual(values, sorted(values))

    def test_single_sample(self) -> None:
        hist = build_histogram([7], BOUNDS)
        for q in (0, 50, 99.9, 100):
            self.assertEqual(percentile(hist, q), 7.0)

    def test_empty_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_invalid_q(self) -> None:
        for bad in (-0.1, 100.1, math.nan, "50", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percentile(self.hist, bad)


class TestMerge(unittest.TestCase):
    def test_merge_equals_combined_build(self) -> None:
        left = build_histogram(SAMPLES[:3], BOUNDS)
        right = build_histogram(SAMPLES[3:], BOUNDS)
        merged = merge_histograms(left, right)
        self.assertEqual(merged, build_histogram(SAMPLES, BOUNDS))

    def test_merge_with_empty(self) -> None:
        hist = build_histogram(SAMPLES, BOUNDS)
        empty = build_histogram([], BOUNDS)
        self.assertEqual(merge_histograms(hist, empty), hist)
        self.assertEqual(merge_histograms(empty, hist), hist)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_merge_is_commutative(self) -> None:
        left = build_histogram([1, 25], BOUNDS)
        right = build_histogram([60], BOUNDS)
        self.assertEqual(merge_histograms(left, right), merge_histograms(right, left))

    def test_mismatched_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms(build_histogram([1], (10,)), build_histogram([1], (20,)))


class TestRecords(unittest.TestCase):
    def test_reads_field(self) -> None:
        records = [{"latency_ms": 5, "route": "/a"}, {"latency_ms": 30}]
        hist = histogram_from_records(records, BOUNDS)
        self.assertEqual(hist.counts, (1, 0, 1, 0))

    def test_custom_field(self) -> None:
        hist = histogram_from_records([{"t": 15}], BOUNDS, field="t")
        self.assertEqual(hist.counts, (0, 1, 0, 0))

    def test_empty_records(self) -> None:
        self.assertEqual(histogram_from_records([], BOUNDS).count, 0)

    def test_malformed_records(self) -> None:
        cases = [
            ([{"latency_ms": 1}, "oops"], "records[1]"),
            ([{"other": 1}], "missing field"),
            ([{"latency_ms": "fast"}], "records[0].latency_ms"),
            ([{"latency_ms": -3}], "non-negative"),
            ([{"latency_ms": None}], "records[0]"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(ValueError, re.escape(message)):
                    histogram_from_records(records, BOUNDS)


class TestJsonExport(unittest.TestCase):
    def test_dict_shape(self) -> None:
        data = to_dict(build_histogram(SAMPLES, BOUNDS))
        self.assertEqual(
            data,
            {
                "buckets": [
                    {"le": 10.0, "count": 2},
                    {"le": 20.0, "count": 2},
                    {"le": 50.0, "count": 1},
                    {"le": "+Inf", "count": 1},
                ],
                "count": 6,
                "max": 100.0,
                "min": 5.0,
                "sum": 180.0,
            },
        )

    def test_json_is_deterministic_and_parseable(self) -> None:
        text = to_json(build_histogram([20, 5], (10, 20)))
        self.assertEqual(
            text,
            '{"buckets":[{"count":1,"le":10.0},{"count":1,"le":20.0},'
            '{"count":0,"le":"+Inf"}],"count":2,"max":20.0,"min":5.0,"sum":25.0}',
        )
        self.assertEqual(json.loads(text)["count"], 2)

    def test_empty_json(self) -> None:
        data = json.loads(to_json(build_histogram([], (10,))))
        self.assertIsNone(data["min"])
        self.assertIsNone(data["max"])
        self.assertEqual(data["sum"], 0.0)


if __name__ == "__main__":
    unittest.main()
