import json
import math
import unittest

from repo_ready.d28d_metric_hist_073 import (
    LatencyHistogram,
    build_histogram,
    histogram_from_dict,
    merge_histograms,
    percentile,
    to_dict,
    to_json,
)

BOUNDS = (10, 20, 50, 100)


class TestBuildHistogram(unittest.TestCase):
    def test_buckets_are_upper_inclusive_with_overflow(self) -> None:
        hist = build_histogram([0, 10, 10.5, 20, 49, 50, 100, 101, 5000], BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 20.0, 50.0, 100.0))
        self.assertEqual(hist.counts, (2, 2, 2, 1, 2))
        self.assertEqual(hist.count, 9)
        self.assertEqual(hist.minimum, 0.0)
        self.assertEqual(hist.maximum, 5000.0)
        self.assertEqual(hist.total, 5340.5)

    def test_sample_order_does_not_matter(self) -> None:
        samples = [3.5, 99, 12, 0.25, 47, 250]
        forward = build_histogram(samples, BOUNDS)
        backward = build_histogram(list(reversed(samples)), BOUNDS)
        self.assertEqual(forward, backward)
        self.assertEqual(to_json(forward), to_json(backward))

    def test_accepts_generators(self) -> None:
        hist = build_histogram((value for value in (1, 2, 3)), iter(BOUNDS))
        self.assertEqual(hist.counts, (3, 0, 0, 0, 0))

    def test_empty_samples(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertEqual(hist.total, 0.0)
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)
        self.assertIsNone(hist.mean)

    def test_mean(self) -> None:
        self.assertEqual(build_histogram([10, 20, 30], BOUNDS).mean, 20.0)

    def test_rejects_invalid_samples(self) -> None:
        for sample in (-1, -0.001, math.nan, math.inf, True, "5", None, [1]):
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    build_histogram([1, sample], BOUNDS)

    def test_rejects_non_iterable_samples(self) -> None:
        for samples in (None, 5, "123", b"12"):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    build_histogram(samples, BOUNDS)  # type: ignore[arg-type]

    def test_rejects_invalid_bounds(self) -> None:
        cases = ([], [10, 10], [20, 10], [-1, 5], [1, math.inf], [math.nan], [False, 1], "12", None)
        for bounds in cases:
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError):
                    build_histogram([1], bounds)  # type: ignore[arg-type]

    def test_single_bound(self) -> None:
        hist = build_histogram([0, 1, 2], [1])
        self.assertEqual(hist.counts, (2, 1))


class TestLatencyHistogramValidation(unittest.TestCase):
    def make(self, **overrides: object) -> LatencyHistogram:
        fields: dict[str, object] = {
            "bounds": (10.0, 20.0),
            "counts": (1, 1, 0),
            "count": 2,
            "total": 20.0,
            "minimum": 5.0,
            "maximum": 15.0,
        }
        fields.update(overrides)
        return LatencyHistogram(**fields)  # type: ignore[arg-type]

    def test_valid_construction(self) -> None:
        self.assertEqual(self.make().counts, (1, 1, 0))

    def test_rejects_inconsistent_fields(self) -> None:
        cases = [
            {"counts": (1, 1)},
            {"counts": (1, -1, 2), "count": 2},
            {"counts": (1, True, 0)},
            {"counts": (1, 1.0, 0)},
            {"count": 3},
            {"count": 2.0},
            {"count": True, "counts": (1, 0, 0)},
            {"total": -1.0},
            {"total": math.nan},
            {"minimum": None},
            {"maximum": None},
            {"minimum": 16.0},
            {"minimum": "5"},
            {"counts": (0, 0, 0), "count": 0},
            {"bounds": (20.0, 10.0)},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.make(**overrides)

    def test_valid_empty_histogram(self) -> None:
        hist = self.make(counts=(0, 0, 0), count=0, total=0.0, minimum=None, maximum=None)
        self.assertEqual(hist.count, 0)

    def test_is_immutable(self) -> None:
        hist = self.make()
        with self.assertRaises(AttributeError):
            hist.count = 5  # type: ignore[misc]


class TestPercentile(unittest.TestCase):
    def test_interpolates_within_bucket(self) -> None:
        hist = build_histogram([12, 14, 16, 18], (10, 20, 30))
        # All samples share the (10, 20] bucket, clamped to the observed range [12, 18].
        self.assertEqual(percentile(hist, 50), 15.0)
        self.assertEqual(percentile(hist, 25), 13.5)
        self.assertEqual(percentile(hist, 100), 18.0)

    def test_extremes_return_observed_min_and_max(self) -> None:
        hist = build_histogram([3, 40, 75, 500], BOUNDS)
        self.assertEqual(percentile(hist, 0), 3.0)
        self.assertEqual(percentile(hist, 100), 500.0)

    def test_uses_bucket_bounds_across_buckets(self) -> None:
        hist = build_histogram([0, 10, 15, 20], (10, 20))
        self.assertEqual(percentile(hist, 50), 10.0)
        self.assertEqual(percentile(hist, 75), 15.0)
        self.assertEqual(percentile(hist, 62.5), 12.5)

    def test_overflow_bucket_interpolates_to_maximum(self) -> None:
        hist = build_histogram([200, 300], (100,))
        self.assertEqual(percentile(hist, 50), 250.0)

    def test_single_sample(self) -> None:
        hist = build_histogram([42], BOUNDS)
        for q in (0, 1, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 42.0)

    def test_monotonic_in_q(self) -> None:
        hist = build_histogram([1, 5, 9, 11, 19, 33, 48, 77, 150, 900], BOUNDS)
        values = [percentile(hist, q) for q in range(101)]
        self.assertEqual(values, sorted(values))

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_rejects_invalid_q(self) -> None:
        hist = build_histogram([1], BOUNDS)
        for q in (-0.1, 100.1, math.nan, True, "50", None):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    percentile(hist, q)  # type: ignore[arg-type]

    def test_rejects_non_histogram(self) -> None:
        with self.assertRaises(ValueError):
            percentile({"counts": [1]}, 50)  # type: ignore[arg-type]


class TestMergeHistograms(unittest.TestCase):
    def test_merge_matches_combined_build(self) -> None:
        first = [1, 15, 70]
        second = [0.5, 30, 2000]
        merged = merge_histograms(build_histogram(first, BOUNDS), build_histogram(second, BOUNDS))
        self.assertEqual(merged, build_histogram(first + second, BOUNDS))

    def test_merge_is_order_independent(self) -> None:
        a = build_histogram([1, 2], BOUNDS)
        b = build_histogram([60], BOUNDS)
        c = build_histogram([300], BOUNDS)
        self.assertEqual(merge_histograms(a, b, c), merge_histograms(c, a, b))

    def test_merge_with_empty(self) -> None:
        full = build_histogram([5, 25], BOUNDS)
        empty = build_histogram([], BOUNDS)
        self.assertEqual(merge_histograms(empty, full), full)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_merge_single(self) -> None:
        hist = build_histogram([5], BOUNDS)
        self.assertEqual(merge_histograms(hist), hist)

    def test_rejects_invalid_merges(self) -> None:
        hist = build_histogram([5], BOUNDS)
        with self.assertRaises(ValueError):
            merge_histograms()
        with self.assertRaises(ValueError):
            merge_histograms(hist, build_histogram([5], (10, 20)))
        with self.assertRaises(ValueError):
            merge_histograms(hist, "not a histogram")  # type: ignore[arg-type]


class TestJsonExport(unittest.TestCase):
    def test_canonical_json(self) -> None:
        hist = build_histogram([5, 25, 150], (10, 50))
        self.assertEqual(
            to_json(hist),
            '{"bounds":[10.0,50.0],"count":3,"counts":[1,1,1],'
            '"max":150.0,"min":5.0,"total":180.0}',
        )

    def test_empty_histogram_json(self) -> None:
        data = json.loads(to_json(build_histogram([], (1,))))
        self.assertEqual(
            data,
            {"bounds": [1.0], "count": 0, "counts": [0, 0], "max": None, "min": None, "total": 0.0},
        )

    def test_round_trip(self) -> None:
        hist = build_histogram([0, 9.75, 33, 101, 4096], BOUNDS)
        self.assertEqual(histogram_from_dict(json.loads(to_json(hist))), hist)
        self.assertEqual(histogram_from_dict(to_dict(hist)), hist)

    def test_to_dict_rejects_non_histogram(self) -> None:
        with self.assertRaises(ValueError):
            to_dict(None)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        good = to_dict(build_histogram([5, 25], (10, 50)))
        cases = [
            None,
            [],
            {key: value for key, value in good.items() if key != "counts"},
            {**good, "extra": 1},
            {**good, "bounds": "10,50"},
            {**good, "counts": (1, 1, 0)},
            {**good, "counts": [1, 1]},
            {**good, "count": "2"},
            {**good, "count": 3},
            {**good, "total": None},
            {**good, "min": None},
            {**good, "max": 1.0},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    histogram_from_dict(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
