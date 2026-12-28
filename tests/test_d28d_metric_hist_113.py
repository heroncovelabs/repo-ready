import json
import unittest

from repo_ready.d28d_metric_hist_113 import (
    DEFAULT_BOUNDS_MS,
    LatencyHistogram,
    merge_histograms,
)


class TestConstruction(unittest.TestCase):
    def test_default_bounds(self) -> None:
        hist = LatencyHistogram()
        self.assertEqual(hist.bounds, DEFAULT_BOUNDS_MS)
        self.assertEqual(len(hist.counts), len(DEFAULT_BOUNDS_MS) + 1)
        self.assertEqual(hist.total, 0)

    def test_none_bounds_means_default(self) -> None:
        self.assertEqual(LatencyHistogram(None).bounds, DEFAULT_BOUNDS_MS)

    def test_custom_bounds_list_is_stored_as_tuple(self) -> None:
        hist = LatencyHistogram([1, 2.5, 10])
        self.assertEqual(hist.bounds, (1.0, 2.5, 10.0))
        self.assertEqual(len(hist.counts), 4)

    def test_rejects_bad_bounds_container(self) -> None:
        for bounds in ("1,2", 5, {1.0, 2.0}, b"ab"):
            with self.subTest(bounds=bounds):
                with self.assertRaises(TypeError):
                    LatencyHistogram(bounds)

    def test_rejects_empty_bounds(self) -> None:
        with self.assertRaises(ValueError):
            LatencyHistogram([])
        with self.assertRaises(ValueError):
            LatencyHistogram(())

    def test_rejects_bad_bound_values(self) -> None:
        for bounds in (
            [True, 2.0],
            ["1", 2.0],
            [None, 2.0],
            [float("nan")],
            [float("inf")],
            [0.0, 1.0],
            [-1.0, 1.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [10 ** 400],
        ):
            with self.subTest(bounds=bounds):
                with self.assertRaises((TypeError, ValueError)):
                    LatencyHistogram(bounds)

    def test_bound_too_large_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            LatencyHistogram([10 ** 400])


class TestObserve(unittest.TestCase):
    def test_bucket_boundaries_are_upper_inclusive(self) -> None:
        hist = LatencyHistogram([1.0, 5.0])
        hist.observe(0.0)
        hist.observe(1.0)
        hist.observe(1.5)
        hist.observe(5.0)
        hist.observe(5.5)
        self.assertEqual(hist.counts, [2, 2, 1])
        self.assertEqual(hist.total, 5)

    def test_zero_and_large_values(self) -> None:
        hist = LatencyHistogram([1.0])
        hist.observe(0)
        hist.observe(10 ** 300)
        self.assertEqual(hist.counts, [1, 1])
        self.assertEqual(hist.min_ms, 0.0)
        self.assertEqual(hist.max_ms, 1e300)

    def test_tracks_sum_min_max(self) -> None:
        hist = LatencyHistogram()
        hist.observe_all([3, 1, 7])
        self.assertEqual(hist.sum_ms, 11.0)
        self.assertEqual(hist.min_ms, 1.0)
        self.assertEqual(hist.max_ms, 7.0)

    def test_observe_rejects_bool(self) -> None:
        hist = LatencyHistogram()
        with self.assertRaises(TypeError):
            hist.observe(True)

    def test_observe_rejects_non_numeric(self) -> None:
        hist = LatencyHistogram()
        for value in ("5", None, [1.0], {"v": 1}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    hist.observe(value)
        self.assertEqual(hist.total, 0)

    def test_observe_rejects_non_finite(self) -> None:
        hist = LatencyHistogram()
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hist.observe(value)

    def test_observe_rejects_negative(self) -> None:
        hist = LatencyHistogram()
        with self.assertRaises(ValueError):
            hist.observe(-0.001)

    def test_observe_rejects_too_large_int(self) -> None:
        hist = LatencyHistogram()
        with self.assertRaises(ValueError):
            hist.observe(10 ** 400)
        self.assertEqual(hist.total, 0)

    def test_observe_all_is_atomic(self) -> None:
        hist = LatencyHistogram()
        hist.observe(2.0)
        before = hist.to_json()
        with self.assertRaises(ValueError):
            hist.observe_all([1.0, 2.0, -1.0])
        with self.assertRaises(TypeError):
            hist.observe_all([1.0, "x"])
        self.assertEqual(hist.to_json(), before)

    def test_observe_all_empty_is_noop(self) -> None:
        hist = LatencyHistogram()
        hist.observe_all([])
        self.assertEqual(hist.total, 0)
        self.assertIsNone(hist.min_ms)

    def test_observe_all_rejects_non_iterable(self) -> None:
        hist = LatencyHistogram()
        for values in (5, None, "123", b"12"):
            with self.subTest(values=values):
                with self.assertRaises(TypeError):
                    hist.observe_all(values)

    def test_observe_all_rejects_nested_list_element(self) -> None:
        hist = LatencyHistogram()
        with self.assertRaises(TypeError):
            hist.observe_all([[1.0]])

    def test_sum_overflow_is_rejected(self) -> None:
        hist = LatencyHistogram()
        big = 1.7e308
        hist.observe(big)
        with self.assertRaises(ValueError):
            hist.observe(big)
        self.assertEqual(hist.total, 1)


class TestPercentile(unittest.TestCase):
    def test_empty_returns_none(self) -> None:
        self.assertIsNone(LatencyHistogram().percentile(50))
        self.assertIsNone(LatencyHistogram().mean())

    def test_single_value_is_exact(self) -> None:
        hist = LatencyHistogram()
        hist.observe(7.0)
        for p in (0, 50, 99, 100):
            with self.subTest(p=p):
                self.assertEqual(hist.percentile(p), 7.0)

    def test_linear_interpolation_within_bucket(self) -> None:
        hist = LatencyHistogram([10.0, 20.0])
        for value in (11, 12, 13, 14):
            hist.observe(value)
        # all four in (10, 20]; edges tightened to observed [11, 14]
        self.assertEqual(hist.percentile(0), 11.0)
        self.assertAlmostEqual(hist.percentile(50), 12.5)
        self.assertEqual(hist.percentile(100), 14.0)

    def test_interpolation_across_buckets(self) -> None:
        hist = LatencyHistogram([10.0, 20.0])
        hist.observe_all([5, 5, 15, 15])
        self.assertAlmostEqual(hist.percentile(50), 10.0)
        # second bucket edges tightened to [10, 15]
        self.assertAlmostEqual(hist.percentile(75), 12.5)

    def test_overflow_bucket_uses_max(self) -> None:
        hist = LatencyHistogram([10.0])
        hist.observe_all([5, 50])
        self.assertEqual(hist.percentile(100), 50.0)
        self.assertGreater(hist.percentile(75), 10.0)
        self.assertLessEqual(hist.percentile(75), 50.0)

    def test_monotonic_in_p(self) -> None:
        hist = LatencyHistogram()
        hist.observe_all([0.5, 1.5, 3, 8, 15, 40, 90, 300, 4000, 12000])
        values = [hist.percentile(p) for p in range(0, 101, 5)]
        self.assertEqual(values, sorted(values))

    def test_result_clamped_to_observed_range(self) -> None:
        hist = LatencyHistogram([100.0])
        hist.observe_all([30, 40])
        for p in (0, 1, 50, 99, 100):
            with self.subTest(p=p):
                v = hist.percentile(p)
                self.assertGreaterEqual(v, 30.0)
                self.assertLessEqual(v, 40.0)

    def test_rejects_invalid_percentile(self) -> None:
        hist = LatencyHistogram()
        hist.observe(1.0)
        for p in (-0.1, 100.1, float("nan"), float("inf")):
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    hist.percentile(p)
        for p in (True, "50", None, [50]):
            with self.subTest(p=p):
                with self.assertRaises(TypeError):
                    hist.percentile(p)

    def test_percentile_validates_before_empty_check(self) -> None:
        with self.assertRaises(ValueError):
            LatencyHistogram().percentile(101)

    def test_mean(self) -> None:
        hist = LatencyHistogram()
        hist.observe_all([1, 2, 3, 4])
        self.assertEqual(hist.mean(), 2.5)


class TestMerge(unittest.TestCase):
    def test_merge_adds_counts_and_extremes(self) -> None:
        a = LatencyHistogram([10.0])
        b = LatencyHistogram([10.0])
        a.observe_all([1, 20])
        b.observe_all([5])
        merged = a.merge(b)
        self.assertEqual(merged.counts, [2, 1])
        self.assertEqual(merged.total, 3)
        self.assertEqual(merged.sum_ms, 26.0)
        self.assertEqual(merged.min_ms, 1.0)
        self.assertEqual(merged.max_ms, 20.0)

    def test_merge_does_not_mutate_inputs(self) -> None:
        a = LatencyHistogram()
        b = LatencyHistogram()
        a.observe(1)
        b.observe(2)
        before_a, before_b = a.to_json(), b.to_json()
        a.merge(b)
        self.assertEqual(a.to_json(), before_a)
        self.assertEqual(b.to_json(), before_b)

    def test_merge_with_empty(self) -> None:
        a = LatencyHistogram()
        a.observe(3)
        merged = a.merge(LatencyHistogram())
        self.assertEqual(merged.to_dict(), a.to_dict())
        both_empty = LatencyHistogram().merge(LatencyHistogram())
        self.assertIsNone(both_empty.min_ms)
        self.assertIsNone(both_empty.max_ms)

    def test_merge_rejects_different_bounds(self) -> None:
        with self.assertRaises(ValueError):
            LatencyHistogram([1.0]).merge(LatencyHistogram([2.0]))

    def test_merge_rejects_non_histogram(self) -> None:
        for other in ({"counts": []}, [1.0], None, 3):
            with self.subTest(other=other):
                with self.assertRaises(TypeError):
                    LatencyHistogram().merge(other)

    def test_merge_histograms_function(self) -> None:
        parts = []
        for value in (1, 2, 30):
            h = LatencyHistogram()
            h.observe(value)
            parts.append(h)
        combined = merge_histograms(parts)
        self.assertEqual(combined.total, 3)
        self.assertEqual(combined.sum_ms, 33.0)
        self.assertEqual(combined.percentile(100), 30.0)

    def test_merge_histograms_rejects_empty_and_bad_items(self) -> None:
        with self.assertRaises(ValueError):
            merge_histograms([])
        with self.assertRaises(TypeError):
            merge_histograms([LatencyHistogram(), "x"])
        with self.assertRaises(TypeError):
            merge_histograms("abc")
        with self.assertRaises(TypeError):
            merge_histograms(None)


class TestExport(unittest.TestCase):
    def test_to_dict_shape(self) -> None:
        hist = LatencyHistogram([1.0, 2.0])
        hist.observe_all([0.5, 1.5, 9])
        self.assertEqual(
            hist.to_dict(),
            {
                "bounds_ms": [1.0, 2.0],
                "counts": [1, 1, 1],
                "total": 3,
                "sum_ms": 11.0,
                "min_ms": 0.5,
                "max_ms": 9.0,
            },
        )

    def test_to_dict_empty(self) -> None:
        d = LatencyHistogram([1.0]).to_dict()
        self.assertEqual(d["counts"], [0, 0])
        self.assertIsNone(d["min_ms"])
        self.assertIsNone(d["max_ms"])

    def test_to_json_is_deterministic_and_round_trips(self) -> None:
        a = LatencyHistogram()
        b = LatencyHistogram()
        for value in (3, 150, 7000):
            a.observe(value)
        for value in (7000, 3, 150):
            b.observe(value)
        self.assertEqual(a.to_json(), b.to_json())
        self.assertEqual(json.loads(a.to_json()), a.to_dict())
        self.assertEqual(a.to_json(), json.dumps(a.to_dict(), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    unittest.main()
