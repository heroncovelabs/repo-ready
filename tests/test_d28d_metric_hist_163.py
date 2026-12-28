import json
import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_metric_hist_163 import (
    LatencyHistogram,
    build_histogram,
    histogram_from_dict,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10, 50, 100)


class TestBuildHistogram(unittest.TestCase):
    def test_counts_samples_into_buckets(self) -> None:
        hist = build_histogram([1, 5, 20, 70, 99, 150], BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 50.0, 100.0))
        self.assertEqual(hist.counts, (2, 1, 2, 1))
        self.assertEqual(hist.count, 6)
        self.assertEqual(hist.sum, 345.0)
        self.assertEqual((hist.min, hist.max), (1.0, 150.0))

    def test_boundary_values_are_inclusive_upper(self) -> None:
        hist = build_histogram([0, 10, 50, 100, 100.0001], BOUNDS)
        self.assertEqual(hist.counts, (2, 1, 1, 1))

    def test_empty_samples(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertEqual(hist.sum, 0.0)
        self.assertIsNone(hist.min)
        self.assertIsNone(hist.max)

    def test_accepts_generators(self) -> None:
        hist = build_histogram((x for x in [3, 30]), [10, 50])
        self.assertEqual(hist.counts, (1, 1, 0))

    def test_order_of_samples_does_not_matter(self) -> None:
        samples = [7, 99, 3, 51, 12, 400]
        self.assertEqual(
            build_histogram(samples, BOUNDS),
            build_histogram(list(reversed(samples)), BOUNDS),
        )

    def test_histogram_is_frozen(self) -> None:
        hist = build_histogram([1], BOUNDS)
        with self.assertRaises(FrozenInstanceError):
            hist.count = 2  # type: ignore[misc]

    def test_rejects_invalid_samples(self) -> None:
        for bad, error in [
            (-1, ValueError),
            (math.nan, ValueError),
            (math.inf, ValueError),
            (True, TypeError),
            ("5", TypeError),
            (None, TypeError),
        ]:
            with self.subTest(sample=bad), self.assertRaises(error):
                build_histogram([1, bad], BOUNDS)

    def test_rejects_string_samples(self) -> None:
        with self.assertRaises(TypeError):
            build_histogram("123", BOUNDS)  # type: ignore[arg-type]

    def test_rejects_invalid_bounds(self) -> None:
        for bad, error in [
            ([], ValueError),
            ([0, 10], ValueError),
            ([10, 10], ValueError),
            ([50, 10], ValueError),
            ([-5, 10], ValueError),
            ([10, math.inf], ValueError),
            ([10, "20"], TypeError),
            ("10", TypeError),
            ({10, 20}, TypeError),
        ]:
            with self.subTest(bounds=bad), self.assertRaises(error):
                build_histogram([1], bad)  # type: ignore[arg-type]


class TestPercentile(unittest.TestCase):
    def setUp(self) -> None:
        # 10 samples: 4 in (0, 10], 4 in (10, 50], 2 in (50, 100].
        self.hist = build_histogram([2, 4, 6, 8, 20, 30, 40, 50, 60, 80], BOUNDS)

    def test_interpolates_within_bucket(self) -> None:
        # rank 5 -> 1 of 4 into (10, 50] -> 10 + 40 * 0.25.
        self.assertAlmostEqual(percentile(self.hist, 50), 20.0)
        # rank 9 -> 1 of 2 into (50, 80] (upper clamped to max).
        self.assertAlmostEqual(percentile(self.hist, 90), 65.0)

    def test_first_bucket_lower_is_clamped_to_min(self) -> None:
        # rank 2 -> 2 of 4 into (2, 10] -> 2 + 8 * 0.5.
        self.assertAlmostEqual(percentile(self.hist, 20), 6.0)

    def test_extremes_return_min_and_max(self) -> None:
        self.assertEqual(percentile(self.hist, 0), 2.0)
        self.assertEqual(percentile(self.hist, 100), 80.0)

    def test_overflow_bucket_uses_max(self) -> None:
        hist = build_histogram([200, 400], BOUNDS)
        self.assertAlmostEqual(percentile(hist, 50), 300.0)
        self.assertEqual(percentile(hist, 100), 400.0)

    def test_single_sample(self) -> None:
        hist = build_histogram([42], BOUNDS)
        for q in (0, 1, 50, 99, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 42.0)

    def test_monotonic_in_q(self) -> None:
        values = [percentile(self.hist, q) for q in range(101)]
        self.assertEqual(values, sorted(values))

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_rejects_invalid_q(self) -> None:
        for bad, error in [
            (-0.1, ValueError),
            (100.1, ValueError),
            (math.nan, ValueError),
            (True, TypeError),
            ("50", TypeError),
        ]:
            with self.subTest(q=bad), self.assertRaises(error):
                percentile(self.hist, bad)  # type: ignore[arg-type]


class TestMergeHistograms(unittest.TestCase):
    def test_merge_equals_combined_build(self) -> None:
        a = build_histogram([1, 20, 300], BOUNDS)
        b = build_histogram([5, 60], BOUNDS)
        merged = merge_histograms(a, b)
        self.assertEqual(merged, build_histogram([1, 20, 300, 5, 60], BOUNDS))

    def test_merge_is_order_independent(self) -> None:
        a = build_histogram([1, 20], BOUNDS)
        b = build_histogram([70], BOUNDS)
        c = build_histogram([500], BOUNDS)
        self.assertEqual(merge_histograms(a, b, c), merge_histograms(c, a, b))

    def test_merge_with_empty(self) -> None:
        a = build_histogram([3, 33], BOUNDS)
        empty = build_histogram([], BOUNDS)
        self.assertEqual(merge_histograms(a, empty), a)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_single_histogram_is_unchanged(self) -> None:
        a = build_histogram([3], BOUNDS)
        self.assertEqual(merge_histograms(a), a)

    def test_rejects_mismatched_bounds(self) -> None:
        a = build_histogram([1], BOUNDS)
        b = build_histogram([1], [10, 50])
        with self.assertRaises(ValueError):
            merge_histograms(a, b)

    def test_rejects_non_histogram(self) -> None:
        a = build_histogram([1], BOUNDS)
        with self.assertRaises(TypeError):
            merge_histograms(a, {"counts": [1]})  # type: ignore[arg-type]


class TestJsonExport(unittest.TestCase):
    def test_json_is_compact_and_sorted(self) -> None:
        hist = build_histogram([5, 75], [10, 100])
        self.assertEqual(
            histogram_to_json(hist),
            '{"bounds":[10.0,100.0],"count":2,"counts":[1,1,0],'
            '"max":75.0,"min":5.0,"sum":80.0}',
        )

    def test_empty_json_uses_null(self) -> None:
        data = json.loads(histogram_to_json(build_histogram([], [10])))
        self.assertIsNone(data["min"])
        self.assertIsNone(data["max"])
        self.assertEqual(data["counts"], [0, 0])

    def test_round_trip(self) -> None:
        for samples in ([], [1, 20, 300], [10, 50, 100]):
            with self.subTest(samples=samples):
                hist = build_histogram(samples, BOUNDS)
                restored = histogram_from_dict(json.loads(histogram_to_json(hist)))
                self.assertEqual(restored, hist)
                self.assertIsInstance(restored, LatencyHistogram)

    def test_to_dict_returns_fresh_lists(self) -> None:
        hist = build_histogram([1], BOUNDS)
        data = histogram_to_dict(hist)
        data["counts"].append(9)
        self.assertEqual(hist.counts, (1, 0, 0, 0))


class TestHistogramFromDict(unittest.TestCase):
    def valid(self) -> dict:
        return histogram_to_dict(build_histogram([5, 20], [10, 50]))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            histogram_from_dict([1, 2])  # type: ignore[arg-type]

    def test_rejects_missing_and_extra_keys(self) -> None:
        missing = self.valid()
        del missing["sum"]
        extra = self.valid()
        extra["p99"] = 1
        for record in (missing, extra):
            with self.subTest(record=record), self.assertRaises(ValueError):
                histogram_from_dict(record)

    def test_rejects_malformed_fields(self) -> None:
        cases = [
            ("bounds", [50, 10], ValueError),
            ("bounds", "10,50", TypeError),
            ("counts", [1, 1], ValueError),
            ("counts", [1, -1, 2], ValueError),
            ("counts", [1, 1.0, 0], ValueError),
            ("counts", [1, True, 0], ValueError),
            ("counts", (1, 1, 0), ValueError),
            ("count", 3, ValueError),
            ("count", 2.0, ValueError),
            ("sum", -1, ValueError),
            ("sum", "25", TypeError),
            ("min", None, TypeError),
            ("max", math.nan, ValueError),
            ("min", 30, ValueError),
        ]
        for key, value, error in cases:
            record = self.valid()
            record[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(error):
                histogram_from_dict(record)

    def test_rejects_inconsistent_empty_record(self) -> None:
        record = histogram_to_dict(build_histogram([], [10]))
        record["min"] = 1.0
        with self.assertRaises(ValueError):
            histogram_from_dict(record)


if __name__ == "__main__":
    unittest.main()
