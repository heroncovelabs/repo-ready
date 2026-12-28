import json
import math
import unittest

from repo_ready.d28d_metric_hist_133 import (
    Histogram,
    build_histogram,
    histogram_from_dict,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
)

BOUNDS = (10, 50, 100)
SAMPLES = [5, 10, 20, 50, 70, 100, 150, 200]


class TestBuildHistogram(unittest.TestCase):
    def test_buckets_and_summary(self) -> None:
        hist = build_histogram(SAMPLES, BOUNDS)
        self.assertEqual(hist.bounds, (10.0, 50.0, 100.0))
        self.assertEqual(hist.counts, (2, 2, 2, 2))
        self.assertEqual(hist.count, 8)
        self.assertEqual(hist.total, 605.0)
        self.assertEqual(hist.minimum, 5.0)
        self.assertEqual(hist.maximum, 200.0)

    def test_boundary_values_go_to_lower_bucket(self) -> None:
        hist = build_histogram([0, 10, 10.000001, 100, 100.5], BOUNDS)
        self.assertEqual(hist.counts, (2, 1, 1, 1))

    def test_zero_bound_bucket(self) -> None:
        hist = build_histogram([0, 0, 1], [0, 5])
        self.assertEqual(hist.counts, (2, 1, 0))

    def test_empty_samples(self) -> None:
        hist = build_histogram([], BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.count, 0)
        self.assertEqual(hist.total, 0.0)
        self.assertIsNone(hist.minimum)
        self.assertIsNone(hist.maximum)

    def test_order_independent(self) -> None:
        forward = build_histogram(SAMPLES, BOUNDS)
        backward = build_histogram(reversed(SAMPLES), BOUNDS)
        self.assertEqual(forward, backward)
        self.assertEqual(histogram_to_json(forward), histogram_to_json(backward))

    def test_accepts_generator(self) -> None:
        hist = build_histogram((value for value in SAMPLES), BOUNDS)
        self.assertEqual(hist.count, 8)

    def test_rejects_invalid_samples(self) -> None:
        for sample in (-1, math.nan, math.inf, True, "5", None):
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    build_histogram([1, sample], BOUNDS)

    def test_rejects_non_iterable_like_samples(self) -> None:
        for samples in ("123", b"12", {1: 2}):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    build_histogram(samples, BOUNDS)

    def test_rejects_invalid_bounds(self) -> None:
        for bounds in ([], (), [10, 10], [50, 10], [-1, 5], [1, math.inf], [1, math.nan], [False, 2], "10", None):
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError):
                    build_histogram([1], bounds)


class TestHistogramValidation(unittest.TestCase):
    def test_direct_construction(self) -> None:
        hist = Histogram((1, 2), [1, 0, 0], total=0.5, minimum=0.5, maximum=0.5)
        self.assertEqual(hist.counts, (1, 0, 0))
        self.assertEqual(hist.bounds, (1.0, 2.0))

    def test_rejects_inconsistent_state(self) -> None:
        cases = [
            dict(bounds=(1, 2), counts=(1, 0)),
            dict(bounds=(1, 2), counts=(1, -1, 0), total=1, minimum=1, maximum=1),
            dict(bounds=(1, 2), counts=(1, True, 0), total=1, minimum=1, maximum=1),
            dict(bounds=(1, 2), counts=(1.0, 0, 0), total=1, minimum=1, maximum=1),
            dict(bounds=(1, 2), counts="100"),
            dict(bounds=(1, 2), counts=(0, 0, 0), total=1),
            dict(bounds=(1, 2), counts=(0, 0, 0), minimum=1, maximum=1),
            dict(bounds=(1, 2), counts=(1, 0, 0), total=1),
            dict(bounds=(1, 2), counts=(1, 0, 0), total=1, minimum=1, maximum=0.5),
            dict(bounds=(1, 2), counts=(1, 0, 0), total=1, minimum=1, maximum=1.5),
            dict(bounds=(1, 2), counts=(0, 1, 0), total=1, minimum=0.5, maximum=1.5),
            dict(bounds=(1, 2), counts=(1, 0, 0), total=-1, minimum=1, maximum=1),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Histogram(**kwargs)

    def test_is_frozen(self) -> None:
        hist = build_histogram([1], BOUNDS)
        with self.assertRaises(AttributeError):
            hist.total = 3.0  # type: ignore[misc]


class TestPercentile(unittest.TestCase):
    def setUp(self) -> None:
        self.hist = build_histogram(SAMPLES, BOUNDS)

    def test_interpolated_values(self) -> None:
        expected = {10: 7.0, 25: 10.0, 50: 50.0, 75: 100.0, 90: 160.0}
        for q, value in expected.items():
            with self.subTest(q=q):
                self.assertAlmostEqual(percentile(self.hist, q), value)

    def test_extremes_return_observed_min_and_max(self) -> None:
        self.assertEqual(percentile(self.hist, 0), 5.0)
        self.assertEqual(percentile(self.hist, 100), 200.0)

    def test_monotonic(self) -> None:
        values = [percentile(self.hist, q) for q in range(101)]
        self.assertEqual(values, sorted(values))

    def test_single_sample(self) -> None:
        hist = build_histogram([42], BOUNDS)
        for q in (0, 1, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 42.0)

    def test_skips_empty_buckets(self) -> None:
        hist = build_histogram([1, 2, 300, 400], BOUNDS)
        self.assertAlmostEqual(percentile(hist, 75), 250.0)
        self.assertAlmostEqual(percentile(hist, 50), 10.0)

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram([], BOUNDS), 50))

    def test_rejects_invalid_q(self) -> None:
        for q in (-0.1, 100.1, math.nan, True, "50", None):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    percentile(self.hist, q)


class TestMerge(unittest.TestCase):
    def test_merge_equals_combined_build(self) -> None:
        left = build_histogram(SAMPLES[:3], BOUNDS)
        right = build_histogram(SAMPLES[3:], BOUNDS)
        self.assertEqual(merge_histograms(left, right), build_histogram(SAMPLES, BOUNDS))

    def test_merge_is_commutative(self) -> None:
        left = build_histogram([1, 60], BOUNDS)
        right = build_histogram([20, 500], BOUNDS)
        self.assertEqual(merge_histograms(left, right), merge_histograms(right, left))

    def test_merge_with_empty(self) -> None:
        hist = build_histogram(SAMPLES, BOUNDS)
        empty = build_histogram([], BOUNDS)
        self.assertEqual(merge_histograms(hist, empty), hist)
        self.assertEqual(merge_histograms(empty, hist), hist)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_rejects_mismatched_bounds(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms(build_histogram([1], BOUNDS), build_histogram([1], (10, 50)))

    def test_rejects_non_histograms(self) -> None:
        hist = build_histogram([1], BOUNDS)
        for other in (None, histogram_to_dict(hist), [1]):
            with self.subTest(other=other):
                with self.assertRaises(ValueError):
                    merge_histograms(hist, other)  # type: ignore[arg-type]


class TestJsonExport(unittest.TestCase):
    def test_exact_json(self) -> None:
        hist = build_histogram([5, 20, 150], BOUNDS)
        self.assertEqual(
            histogram_to_json(hist),
            '{"bounds":[10.0,50.0,100.0],"count":3,"counts":[1,1,0,1],'
            '"max":150.0,"min":5.0,"sum":175.0}',
        )

    def test_empty_json(self) -> None:
        payload = json.loads(histogram_to_json(build_histogram([], BOUNDS)))
        self.assertEqual(payload["count"], 0)
        self.assertIsNone(payload["min"])
        self.assertIsNone(payload["max"])

    def test_round_trip(self) -> None:
        for samples in (SAMPLES, [], [0]):
            with self.subTest(samples=samples):
                hist = build_histogram(samples, BOUNDS)
                restored = histogram_from_dict(json.loads(histogram_to_json(hist)))
                self.assertEqual(restored, hist)

    def test_rejects_malformed_records(self) -> None:
        good = histogram_to_dict(build_histogram([5, 20], BOUNDS))
        missing = dict(good)
        del missing["sum"]
        cases = [
            None,
            [],
            "{}",
            missing,
            dict(good, extra=1),
            dict(good, count=3),
            dict(good, count=True),
            dict(good, count="2"),
            dict(good, counts=[1, 1, 0]),
            dict(good, bounds=[10, 5, 100]),
            dict(good, min="5"),
            dict(good, max=None),
            dict(good, sum=math.nan),
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    histogram_from_dict(record)


if __name__ == "__main__":
    unittest.main()
