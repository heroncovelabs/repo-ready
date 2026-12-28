import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_metric_hist_043 import (
    LatencyHistogram,
    build_histogram,
    histogram_from_dict,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10.0, 20.0, 30.0)


class TestBuildHistogram(unittest.TestCase):
    def test_counts_samples_into_buckets(self) -> None:
        hist = build_histogram([5, 15, 25, 12.5, 40], BOUNDS)
        self.assertEqual(hist.bounds, BOUNDS)
        self.assertEqual(hist.counts, (1, 2, 1, 1))
        self.assertEqual(hist.count, 5)
        self.assertEqual(hist.total, 97.5)
        self.assertEqual(hist.minimum, 5.0)
        self.assertEqual(hist.maximum, 40.0)
        self.assertEqual(hist.mean, 19.5)

    def test_boundary_values_are_inclusive_upper_bounds(self) -> None:
        hist = build_histogram([0, 10, 10.000001, 20, 30, 30.5], BOUNDS)
        self.assertEqual(hist.counts, (2, 2, 1, 1))

    def test_empty_input(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertEqual(hist.total, 0.0)
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)
        self.assertIsNone(hist.mean)

    def test_accepts_generators_and_is_order_independent(self) -> None:
        samples = [3, 27, 14, 31, 9]
        forward = build_histogram((s for s in samples), iter(BOUNDS))
        backward = build_histogram(list(reversed(samples)), list(BOUNDS))
        self.assertEqual(forward, backward)

    def test_invalid_samples_raise(self) -> None:
        for bad in (-1, float("nan"), float("inf"), "5", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1, bad], BOUNDS)

    def test_invalid_bounds_raise(self) -> None:
        for bad in ([], [10, 10], [20, 10], [-1, 5], [1, float("inf")], [1, "2"], "123", [False, 1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_histogram([1], bad)

    def test_histogram_is_frozen(self) -> None:
        hist = build_histogram([1], BOUNDS)
        with self.assertRaises(FrozenInstanceError):
            hist.count = 2  # type: ignore[misc]

    def test_inconsistent_direct_construction_raises(self) -> None:
        cases = [
            dict(counts=(1, 0, 0), count=1, total=1.0, minimum=1.0, maximum=1.0),
            dict(counts=(1, 0, 0, 0), count=2, total=1.0, minimum=1.0, maximum=1.0),
            dict(counts=(-1, 1, 0, 0), count=0, total=0.0, minimum=None, maximum=None),
            dict(counts=(0, 0, 0, 0), count=0, total=0.0, minimum=1.0, maximum=None),
            dict(counts=(1, 0, 0, 0), count=1, total=1.0, minimum=None, maximum=None),
            dict(counts=(1, 0, 0, 0), count=1, total=1.0, minimum=5.0, maximum=1.0),
            dict(counts=(1, 0, 0, 0), count=1, total=15.0, minimum=15.0, maximum=15.0),
            dict(counts=(1, 0, 0, 0), count=True, total=1.0, minimum=1.0, maximum=1.0),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LatencyHistogram(bounds=BOUNDS, **kwargs)  # type: ignore[arg-type]


class TestPercentile(unittest.TestCase):
    def test_interpolates_within_bucket(self) -> None:
        hist = build_histogram([5, 15, 25], BOUNDS)
        self.assertEqual(percentile(hist, 50), 15.0)
        self.assertAlmostEqual(percentile(hist, 25), 7.5)  # type: ignore[arg-type]
        self.assertAlmostEqual(percentile(hist, 80), 24.0)  # type: ignore[arg-type]

    def test_extremes_clamp_to_observed_range(self) -> None:
        hist = build_histogram([5, 15, 25], BOUNDS)
        self.assertEqual(percentile(hist, 0), 5.0)
        self.assertEqual(percentile(hist, 100), 25.0)

    def test_overflow_bucket_ends_at_maximum(self) -> None:
        hist = build_histogram([35, 45, 55, 65], BOUNDS)
        self.assertEqual(percentile(hist, 50), 47.5)
        self.assertEqual(percentile(hist, 100), 65.0)

    def test_skips_empty_buckets(self) -> None:
        hist = build_histogram([25, 25], BOUNDS)
        self.assertEqual(percentile(hist, 0), 25.0)
        self.assertEqual(percentile(hist, 50), 25.0)

    def test_monotonic_in_q(self) -> None:
        hist = build_histogram([1, 4, 9, 12, 18, 22, 29, 33, 50], BOUNDS)
        estimates = [percentile(hist, q) for q in range(0, 101, 5)]
        self.assertEqual(estimates, sorted(estimates))  # type: ignore[type-var]

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_invalid_q_raises(self) -> None:
        hist = build_histogram([1], BOUNDS)
        for bad in (-0.1, 100.5, float("nan"), "50", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percentile(hist, bad)  # type: ignore[arg-type]


class TestMergeHistograms(unittest.TestCase):
    def test_merge_matches_building_from_all_samples(self) -> None:
        a = build_histogram([5, 15], BOUNDS)
        b = build_histogram([25, 40], BOUNDS)
        c = build_histogram([], BOUNDS)
        merged = merge_histograms(a, b, c)
        self.assertEqual(merged, build_histogram([5, 15, 25, 40], BOUNDS))

    def test_merge_is_order_independent(self) -> None:
        a = build_histogram([1, 22], BOUNDS)
        b = build_histogram([13, 31], BOUNDS)
        self.assertEqual(merge_histograms(a, b), merge_histograms(b, a))

    def test_merge_single_and_empty(self) -> None:
        a = build_histogram([7], BOUNDS)
        self.assertEqual(merge_histograms(a), a)
        empty = build_histogram([], BOUNDS)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_mismatched_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms(build_histogram([1], BOUNDS), build_histogram([1], (10.0, 20.0)))

    def test_non_histogram_raises(self) -> None:
        with self.assertRaises(TypeError):
            merge_histograms(build_histogram([1], BOUNDS), {"counts": [1]})  # type: ignore[arg-type]


class TestJsonExport(unittest.TestCase):
    def test_to_json_is_stable(self) -> None:
        hist = build_histogram([5, 15, 40], BOUNDS)
        self.assertEqual(
            histogram_to_json(hist),
            '{"buckets":[{"count":1,"le":10.0},{"count":1,"le":20.0},'
            '{"count":0,"le":30.0},{"count":1,"le":"+Inf"}],'
            '"count":3,"max":40.0,"min":5.0,"sum":60.0}',
        )

    def test_empty_histogram_exports_nulls(self) -> None:
        data = json.loads(histogram_to_json(build_histogram([], BOUNDS)))
        self.assertIsNone(data["min"])
        self.assertIsNone(data["max"])
        self.assertEqual(data["count"], 0)

    def test_round_trip(self) -> None:
        for samples in ([], [0, 10, 21.5, 99]):
            hist = build_histogram(samples, BOUNDS)
            with self.subTest(samples=samples):
                self.assertEqual(histogram_from_dict(json.loads(histogram_to_json(hist))), hist)
                self.assertEqual(histogram_from_dict(histogram_to_dict(hist)), hist)

    def test_malformed_records_raise(self) -> None:
        good = histogram_to_dict(build_histogram([5, 15], BOUNDS))
        malformed = [
            [],
            {},
            {**good, "buckets": "nope"},
            {**good, "buckets": good["buckets"][:1]},
            {**good, "buckets": [*good["buckets"][:-1], {"le": 99, "count": 0}]},
            {**good, "buckets": [{"le": 10.0}, *good["buckets"][1:]]},
            {**good, "buckets": [{"le": 10.0, "count": "1"}, *good["buckets"][1:]]},
            {**good, "buckets": [good["buckets"][1], good["buckets"][0], *good["buckets"][2:]]},
            {**good, "count": 3},
            {**good, "count": None},
            {**good, "sum": -1},
            {**good, "min": "5"},
            {**good, "max": None},
        ]
        for record in malformed:
            with self.subTest(record=record), self.assertRaises(ValueError):
                histogram_from_dict(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
