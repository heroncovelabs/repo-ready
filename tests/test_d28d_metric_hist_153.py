import json
import math
import unittest

from repo_ready.d28d_metric_hist_153 import (
    SCHEMA_VERSION,
    LatencyHistogram,
    build_histogram,
    from_dict,
    from_json,
    merge_histograms,
    percentile,
    to_dict,
    to_json,
)

BOUNDS = (10.0, 20.0, 50.0)


class TestBuildHistogram(unittest.TestCase):
    def test_counts_samples_into_buckets(self) -> None:
        hist = build_histogram(BOUNDS, [1, 10, 11, 20, 49, 50, 51, 500])
        self.assertEqual(hist.counts, (2, 2, 2, 2))
        self.assertEqual(hist.total, 8)
        self.assertEqual(hist.sum, 692.0)
        self.assertEqual(hist.min_value, 1.0)
        self.assertEqual(hist.max_value, 500.0)
        self.assertEqual(hist.mean, 86.5)

    def test_boundary_value_goes_to_lower_bucket(self) -> None:
        for value, index in ((0, 0), (10.0, 0), (10.000001, 1), (50, 2), (50.5, 3)):
            with self.subTest(value=value):
                counts = build_histogram(BOUNDS, [value]).counts
                self.assertEqual(counts[index], 1)

    def test_empty_samples(self) -> None:
        hist = build_histogram(BOUNDS)
        self.assertEqual(hist.counts, (0, 0, 0, 0))
        self.assertEqual(hist.total, 0)
        self.assertIsNone(hist.mean)
        self.assertIsNone(hist.min_value)
        self.assertIsNone(hist.max_value)

    def test_order_independent(self) -> None:
        samples = [5, 42, 17, 3, 99, 20]
        self.assertEqual(
            build_histogram(BOUNDS, samples),
            build_histogram(BOUNDS, list(reversed(samples))),
        )

    def test_accepts_generator_and_list_bounds(self) -> None:
        hist = build_histogram([1, 2], (x for x in (0.5, 1.5)))
        self.assertEqual(hist.bounds, (1.0, 2.0))
        self.assertEqual(hist.counts, (1, 1, 0))

    def test_invalid_bounds(self) -> None:
        cases = {
            "empty": ((), ValueError),
            "not increasing": ((5, 5), ValueError),
            "decreasing": ((5, 1), ValueError),
            "negative": ((-1, 2), ValueError),
            "nan": ((math.nan,), ValueError),
            "inf": ((math.inf,), ValueError),
            "bool": ((True, 2), TypeError),
            "string item": (("1",), TypeError),
            "string": ("12", TypeError),
            "not a sequence": (12, TypeError),
        }
        for name, (bounds, error) in cases.items():
            with self.subTest(name=name), self.assertRaises(error):
                build_histogram(bounds, [])

    def test_invalid_samples(self) -> None:
        cases = {
            "negative": (-0.1, ValueError),
            "nan": (math.nan, ValueError),
            "inf": (math.inf, ValueError),
            "bool": (False, TypeError),
            "none": (None, TypeError),
            "string": ("3", TypeError),
        }
        for name, (sample, error) in cases.items():
            with self.subTest(name=name), self.assertRaises(error):
                build_histogram(BOUNDS, [1, sample])


class TestLatencyHistogramValidation(unittest.TestCase):
    def test_rejects_inconsistent_fields(self) -> None:
        cases = {
            "counts length": dict(counts=(1, 0, 0), sum=1, min_value=1, max_value=1),
            "negative count": dict(counts=(-1, 0, 0, 0)),
            "bool count": dict(counts=(True, 0, 0, 0), sum=1, min_value=1, max_value=1),
            "empty with min": dict(counts=(0, 0, 0, 0), min_value=1.0),
            "empty with sum": dict(counts=(0, 0, 0, 0), sum=3.0),
            "missing max": dict(counts=(1, 0, 0, 0), sum=1, min_value=1),
            "min above max": dict(counts=(2, 0, 0, 0), sum=8, min_value=5, max_value=3),
            "min wrong bucket": dict(counts=(1, 0, 0, 0), sum=15, min_value=15, max_value=15),
            "max wrong bucket": dict(counts=(1, 1, 0, 0), sum=65, min_value=5, max_value=60),
        }
        for name, fields in cases.items():
            with self.subTest(name=name), self.assertRaises((TypeError, ValueError)):
                LatencyHistogram(BOUNDS, **fields)

    def test_counts_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            LatencyHistogram(BOUNDS, [0, 0, 0, 0])  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        hist = build_histogram(BOUNDS, [1])
        with self.assertRaises(AttributeError):
            hist.sum = 2.0  # type: ignore[misc]


class TestPercentile(unittest.TestCase):
    def test_interpolates_within_bucket(self) -> None:
        hist = build_histogram((10, 20), [2, 4, 6, 8, 12, 14, 16, 18, 19, 20])
        # Bucket (0, 10] clamps its lower edge to min=2: rank 2 of 4 -> 2 + 8 * 0.5.
        self.assertEqual(percentile(hist, 20), 6.0)
        self.assertEqual(percentile(hist, 40), 10.0)
        self.assertAlmostEqual(percentile(hist, 50), 10 + 10 / 6)
        self.assertEqual(percentile(hist, 100), 20.0)

    def test_extremes_match_observed_range(self) -> None:
        hist = build_histogram(BOUNDS, [3, 7, 12, 45])
        self.assertEqual(percentile(hist, 0), 3.0)
        self.assertEqual(percentile(hist, 100), 45.0)

    def test_overflow_bucket_ends_at_max(self) -> None:
        hist = build_histogram(BOUNDS, [60, 80, 100, 120])
        self.assertEqual(percentile(hist, 50), 90.0)
        self.assertEqual(percentile(hist, 100), 120.0)

    def test_single_sample(self) -> None:
        hist = build_histogram(BOUNDS, [15])
        for q in (0, 1, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(hist, q), 15.0)

    def test_skips_empty_buckets(self) -> None:
        hist = build_histogram(BOUNDS, [5, 45])
        self.assertEqual(percentile(hist, 50), 10.0)
        self.assertEqual(percentile(hist, 75), 32.5)

    def test_monotonic(self) -> None:
        hist = build_histogram(BOUNDS, [1, 3, 9, 11, 19, 25, 33, 49, 70, 90])
        values = [percentile(hist, q) for q in range(101)]
        self.assertEqual(values, sorted(values))

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(build_histogram(BOUNDS), 50))

    def test_invalid_q(self) -> None:
        hist = build_histogram(BOUNDS, [1])
        for q, error in ((-1, ValueError), (100.5, ValueError), (math.nan, ValueError),
                         (True, TypeError), ("50", TypeError), (None, TypeError)):
            with self.subTest(q=q), self.assertRaises(error):
                percentile(hist, q)  # type: ignore[arg-type]


class TestMerge(unittest.TestCase):
    def test_merge_equals_combined_build(self) -> None:
        a = build_histogram(BOUNDS, [1, 15, 70])
        b = build_histogram(BOUNDS, [9, 30, 40, 200])
        self.assertEqual(
            merge_histograms(a, b), build_histogram(BOUNDS, [1, 15, 70, 9, 30, 40, 200])
        )

    def test_merge_with_empty(self) -> None:
        a = build_histogram(BOUNDS, [12, 33])
        empty = build_histogram(BOUNDS)
        self.assertEqual(merge_histograms(empty, a, empty), a)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_merge_single(self) -> None:
        a = build_histogram(BOUNDS, [12])
        self.assertEqual(merge_histograms(a), a)

    def test_merge_is_commutative(self) -> None:
        a = build_histogram(BOUNDS, [1, 2])
        b = build_histogram(BOUNDS, [55])
        self.assertEqual(merge_histograms(a, b), merge_histograms(b, a))

    def test_merge_errors(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms()
        with self.assertRaises(ValueError):
            merge_histograms(build_histogram(BOUNDS), build_histogram((10, 20)))
        with self.assertRaises(TypeError):
            merge_histograms(build_histogram(BOUNDS), {"bounds": BOUNDS})  # type: ignore[arg-type]


class TestJsonExport(unittest.TestCase):
    def test_canonical_json(self) -> None:
        hist = build_histogram((10, 20), [5, 15, 25])
        self.assertEqual(
            to_json(hist),
            '{"bounds":[10.0,20.0],"counts":[1,1,1],"max":25.0,"min":5.0,'
            '"sum":45.0,"version":1}',
        )

    def test_round_trip(self) -> None:
        for samples in ([], [0], [1.5, 22.25, 49.0, 1000]):
            with self.subTest(samples=samples):
                hist = build_histogram(BOUNDS, samples)
                self.assertEqual(from_json(to_json(hist)), hist)
                self.assertEqual(from_dict(to_dict(hist)), hist)

    def test_deterministic_output(self) -> None:
        a = build_histogram(BOUNDS, [3, 30, 300])
        b = build_histogram(BOUNDS, [300, 3, 30])
        self.assertEqual(to_json(a), to_json(b))

    def test_from_dict_accepts_integers(self) -> None:
        record = {"version": 1, "bounds": [10], "counts": [1, 0], "sum": 4, "min": 4, "max": 4}
        hist = from_dict(record)
        self.assertEqual(hist.bounds, (10.0,))
        self.assertEqual(hist.min_value, 4.0)

    def test_malformed_records(self) -> None:
        good = to_dict(build_histogram(BOUNDS, [5]))
        cases = {
            "missing key": {k: v for k, v in good.items() if k != "sum"},
            "unknown key": {**good, "extra": 1},
            "bad version": {**good, "version": 2},
            "bool version": {**good, "version": True},
            "bounds not list": {**good, "bounds": "10,20,50"},
            "counts not list": {**good, "counts": 1},
            "count string": {**good, "counts": ["1", 0, 0, 0]},
            "count float": {**good, "counts": [1.0, 0, 0, 0]},
            "wrong length": {**good, "counts": [1, 0]},
            "sum negative": {**good, "sum": -5},
            "min null on non-empty": {**good, "min": None},
            "bounds unsorted": {**good, "bounds": [20, 10, 50]},
        }
        for name, record in cases.items():
            with self.subTest(name=name), self.assertRaises((TypeError, ValueError)):
                from_dict(record)

    def test_from_dict_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            from_dict([1, 2])  # type: ignore[arg-type]

    def test_from_json_errors(self) -> None:
        with self.assertRaises(ValueError):
            from_json("{not json")
        with self.assertRaises(TypeError):
            from_json("[]")
        with self.assertRaises(TypeError):
            from_json(b"{}")  # type: ignore[arg-type]

    def test_schema_version_in_export(self) -> None:
        payload = json.loads(to_json(build_histogram(BOUNDS)))
        self.assertEqual(payload["version"], SCHEMA_VERSION)
        self.assertIsNone(payload["min"])


if __name__ == "__main__":
    unittest.main()
