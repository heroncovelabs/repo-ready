import json
import math
import unittest

from repo_ready.d28d_metric_hist_033 import (
    LatencyHistogram,
    build_histogram,
    histogram_from_dict,
    histogram_to_dict,
    histogram_to_json,
    merge_histograms,
    percentile,
    validate_bounds,
)

BOUNDS = (10, 50, 100)
VALUES = [5, 20, 30, 60, 200]


class TestValidateBounds(unittest.TestCase):
    def test_returns_float_tuple(self) -> None:
        self.assertEqual(validate_bounds([1, 2.5, 3]), (1.0, 2.5, 3.0))

    def test_rejects_invalid_bounds(self) -> None:
        cases = {
            "empty": ([], ValueError),
            "not increasing": ([1, 1], ValueError),
            "decreasing": ([5, 1], ValueError),
            "negative": ([-1, 1], ValueError),
            "nan": ([math.nan], ValueError),
            "inf": ([1, math.inf], ValueError),
            "bool": ([True, 2], TypeError),
            "string item": (["1"], TypeError),
            "string": ("123", TypeError),
            "not a sequence": ({1, 2}, TypeError),
        }
        for name, (bounds, error) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(error):
                    validate_bounds(bounds)


class TestBuildHistogram(unittest.TestCase):
    def test_counts_values_into_buckets(self) -> None:
        histogram = build_histogram(VALUES, BOUNDS)
        self.assertEqual(histogram.bounds, (10.0, 50.0, 100.0))
        self.assertEqual(histogram.counts, (1, 2, 1, 1))
        self.assertEqual(histogram.count, 5)
        self.assertEqual(histogram.total, 315.0)
        self.assertEqual(histogram.minimum, 5.0)
        self.assertEqual(histogram.maximum, 200.0)

    def test_bounds_are_upper_inclusive(self) -> None:
        histogram = build_histogram([0, 10, 10.000001, 100, 100.5], BOUNDS)
        self.assertEqual(histogram.counts, (2, 1, 1, 1))

    def test_empty_values(self) -> None:
        histogram = build_histogram([], BOUNDS)
        self.assertEqual(histogram, LatencyHistogram.empty(BOUNDS))
        self.assertEqual(histogram.counts, (0, 0, 0, 0))
        self.assertEqual(histogram.count, 0)
        self.assertIsNone(histogram.minimum)
        self.assertIsNone(histogram.maximum)

    def test_order_does_not_matter(self) -> None:
        self.assertEqual(build_histogram(VALUES, BOUNDS), build_histogram(reversed(VALUES), BOUNDS))

    def test_accepts_generator(self) -> None:
        histogram = build_histogram((value for value in VALUES), BOUNDS)
        self.assertEqual(histogram.count, 5)

    def test_rejects_invalid_values(self) -> None:
        cases = {
            "negative": ([1, -0.5], ValueError),
            "nan": ([math.nan], ValueError),
            "inf": ([math.inf], ValueError),
            "bool": ([False], TypeError),
            "string item": (["5"], TypeError),
            "none": ([None], TypeError),
            "string": ("12", TypeError),
        }
        for name, (values, error) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(error):
                    build_histogram(values, BOUNDS)

    def test_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            build_histogram([1], [])


class TestLatencyHistogramValidation(unittest.TestCase):
    def test_rejects_inconsistent_fields(self) -> None:
        cases = {
            "list bounds": (dict(bounds=[1.0], counts=(0, 0)), TypeError),
            "wrong count length": (dict(bounds=(1.0,), counts=(0,)), ValueError),
            "list counts": (dict(bounds=(1.0,), counts=[0, 0]), ValueError),
            "negative count": (dict(bounds=(1.0,), counts=(-1, 0)), ValueError),
            "float count": (dict(bounds=(1.0,), counts=(1.0, 0)), TypeError),
            "empty with min": (dict(bounds=(1.0,), counts=(0, 0), minimum=0.5, maximum=0.5), ValueError),
            "empty with total": (dict(bounds=(1.0,), counts=(0, 0), total=1.0), ValueError),
            "missing min": (dict(bounds=(1.0,), counts=(1, 0), total=0.5, maximum=0.5), ValueError),
            "min above max": (dict(bounds=(1.0,), counts=(2, 0), total=1.0, minimum=0.7, maximum=0.3), ValueError),
            "min in empty bucket": (dict(bounds=(1.0,), counts=(0, 1), total=2.0, minimum=0.5, maximum=2.0), ValueError),
            "max in empty bucket": (dict(bounds=(1.0,), counts=(1, 0), total=0.5, minimum=0.5, maximum=2.0), ValueError),
            "negative total": (dict(bounds=(1.0,), counts=(1, 0), total=-1.0, minimum=0.5, maximum=0.5), ValueError),
        }
        for name, (kwargs, error) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(error):
                    LatencyHistogram(**kwargs)


class TestMergeHistograms(unittest.TestCase):
    def test_merge_matches_combined_build(self) -> None:
        first = build_histogram(VALUES[:2], BOUNDS)
        second = build_histogram(VALUES[2:], BOUNDS)
        self.assertEqual(merge_histograms(first, second), build_histogram(VALUES, BOUNDS))

    def test_merge_is_commutative(self) -> None:
        first = build_histogram([1, 70], BOUNDS)
        second = build_histogram([40, 500], BOUNDS)
        self.assertEqual(merge_histograms(first, second), merge_histograms(second, first))

    def test_merge_with_empty(self) -> None:
        histogram = build_histogram(VALUES, BOUNDS)
        empty = LatencyHistogram.empty(BOUNDS)
        self.assertEqual(merge_histograms(histogram, empty), histogram)
        self.assertEqual(merge_histograms(empty, histogram), histogram)
        self.assertEqual(merge_histograms(empty, empty), empty)

    def test_rejects_mismatched_bounds(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms(build_histogram([1], BOUNDS), build_histogram([1], (10, 50)))

    def test_rejects_non_histograms(self) -> None:
        with self.assertRaises(TypeError):
            merge_histograms(build_histogram([1], BOUNDS), {"counts": [1]})


class TestPercentile(unittest.TestCase):
    def setUp(self) -> None:
        self.histogram = build_histogram(VALUES, BOUNDS)

    def test_interpolates_within_buckets(self) -> None:
        expected = {0: 5.0, 10: 7.5, 20: 10.0, 50: 40.0, 80: 100.0, 90: 150.0, 100: 200.0}
        for q, value in expected.items():
            with self.subTest(q=q):
                self.assertAlmostEqual(percentile(self.histogram, q), value)

    def test_is_monotonic(self) -> None:
        results = [percentile(self.histogram, q) for q in range(101)]
        self.assertEqual(results, sorted(results))

    def test_single_value(self) -> None:
        histogram = build_histogram([42], BOUNDS)
        for q in (0, 50, 99.9, 100):
            with self.subTest(q=q):
                self.assertEqual(percentile(histogram, q), 42.0)

    def test_empty_histogram_returns_none(self) -> None:
        self.assertIsNone(percentile(LatencyHistogram.empty(BOUNDS), 50))

    def test_rejects_invalid_q(self) -> None:
        cases = {-1: ValueError, 100.01: ValueError, math.nan: ValueError, "50": TypeError, True: TypeError}
        for q, error in cases.items():
            with self.subTest(q=q):
                with self.assertRaises(error):
                    percentile(self.histogram, q)

    def test_rejects_non_histogram(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1, 2, 3], 50)


class TestJsonExport(unittest.TestCase):
    def test_json_is_compact_and_sorted(self) -> None:
        self.assertEqual(
            histogram_to_json(build_histogram([5, 60], (10, 50))),
            '{"bounds":[10.0,50.0],"count":2,"counts":[1,0,1],"max":60.0,"min":5.0,"sum":65.0}',
        )

    def test_empty_json(self) -> None:
        self.assertEqual(
            histogram_to_json(LatencyHistogram.empty([10])),
            '{"bounds":[10.0],"count":0,"counts":[0,0],"max":null,"min":null,"sum":0.0}',
        )

    def test_output_is_deterministic(self) -> None:
        first = histogram_to_json(build_histogram(VALUES, BOUNDS))
        second = histogram_to_json(build_histogram(list(reversed(VALUES)), BOUNDS))
        self.assertEqual(first, second)

    def test_round_trip(self) -> None:
        for values in (VALUES, []):
            with self.subTest(values=values):
                histogram = build_histogram(values, BOUNDS)
                record = json.loads(histogram_to_json(histogram))
                self.assertEqual(histogram_from_dict(record), histogram)
                self.assertEqual(histogram_to_dict(histogram), record)

    def test_rejects_non_histogram(self) -> None:
        with self.assertRaises(TypeError):
            histogram_to_json({"bounds": [1]})


class TestHistogramFromDict(unittest.TestCase):
    def setUp(self) -> None:
        self.record = histogram_to_dict(build_histogram(VALUES, BOUNDS))

    def _with(self, **changes: object) -> dict[str, object]:
        return {**self.record, **changes}

    def test_rejects_malformed_records(self) -> None:
        missing = dict(self.record)
        del missing["sum"]
        cases = {
            "not a mapping": ([1, 2], TypeError),
            "missing key": (missing, ValueError),
            "unknown key": (self._with(extra=1), ValueError),
            "bounds not list": (self._with(bounds="10,50,100"), TypeError),
            "counts not list": (self._with(counts=(1, 2, 1, 1)), TypeError),
            "bad bounds": (self._with(bounds=[10, 5, 100]), ValueError),
            "counts length": (self._with(counts=[1, 2, 1]), ValueError),
            "string count": (self._with(counts=[1, "2", 1, 1]), TypeError),
            "count mismatch": (self._with(count=4), ValueError),
            "bool count": (self._with(count=True), ValueError),
            "string sum": (self._with(sum="315"), TypeError),
            "negative min": (self._with(min=-1), ValueError),
            "missing max": (self._with(max=None), ValueError),
        }
        for name, (record, error) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(error):
                    histogram_from_dict(record)


if __name__ == "__main__":
    unittest.main()
