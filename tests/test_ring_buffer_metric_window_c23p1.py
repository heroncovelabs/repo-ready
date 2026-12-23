import math
import unittest

from repo_ready.ring_buffer_metric_window_c23p1 import RingBufferMetricWindow


def window_of(values, capacity=None):
    window = RingBufferMetricWindow(capacity or max(1, len(values)))
    window.extend(values)
    return window


class BufferTests(unittest.TestCase):
    def test_new_window_is_empty(self):
        window = RingBufferMetricWindow(3)
        self.assertEqual(window.capacity, 3)
        self.assertEqual(len(window), 0)
        self.assertEqual(window.values(), ())

    def test_add_evicts_oldest_across_wraparounds(self):
        window = RingBufferMetricWindow(3)
        for value in range(1, 9):
            window.add(value)
        self.assertEqual(window.values(), (6, 7, 8))
        self.assertEqual(len(window), 3)

    def test_extend_longer_than_capacity_from_generator(self):
        window = RingBufferMetricWindow(2)
        window.extend(value for value in [5, 4, 3])
        self.assertEqual(window.values(), (4, 3))

    def test_capacity_one_keeps_latest(self):
        window = window_of([9, 2], capacity=1)
        self.assertEqual(
            (window.min(), window.max(), window.mean(), window.percentile(50)),
            (2, 2, 2.0, 2),
        )

    def test_clear_keeps_capacity_and_allows_reuse(self):
        window = window_of([1, 2], capacity=2)
        window.clear()
        self.assertEqual((len(window), window.capacity), (0, 2))
        window.add(7)
        self.assertEqual(window.values(), (7,))


class StatisticsTests(unittest.TestCase):
    def test_min_max_mean(self):
        window = window_of([3, -1.5, 10, 0.5])
        self.assertEqual(window.min(), -1.5)
        self.assertEqual(window.max(), 10)
        self.assertEqual(window.mean(), 3.0)

    def test_statistics_ignore_evicted_samples(self):
        window = window_of([-100, 100, 2, 3, 4], capacity=3)
        self.assertEqual((window.min(), window.max(), window.mean()), (2, 4, 3.0))

    def test_mean_is_exact_despite_cancellation(self):
        self.assertEqual(window_of([1e16, 1.0, -1e16]).mean(), 1 / 3)

    def test_mean_does_not_overflow_on_large_floats(self):
        self.assertEqual(window_of([1e308, 1e308]).mean(), 1e308)

    def test_huge_integers_stay_exact(self):
        huge = 10**400
        window = window_of([huge, huge + 1])
        self.assertEqual((window.min(), window.max()), (huge, huge + 1))
        self.assertEqual(window.percentile(100), huge + 1)
        with self.assertRaises(OverflowError):
            window.mean()

    def test_nearest_rank_percentiles(self):
        window = window_of([50, 15, 40, 20, 35])
        expected = {0: 15, 5: 15, 20: 15, 30: 20, 40: 20, 50: 35, 95: 50, 100: 50}
        for percent, value in expected.items():
            with self.subTest(percent=percent):
                self.assertEqual(window.percentile(percent), value)

    def test_percentile_rank_boundaries_are_exact(self):
        window = window_of(list(range(1, 1001)))
        self.assertEqual(window.percentile(99.9), 999)
        self.assertEqual(window.percentile(99.91), 1000)
        self.assertEqual(window.percentile(0.1), 1)
        self.assertEqual(window_of(list(range(1, 101))).percentile(7.0), 7)

    def test_queries_do_not_reorder_samples(self):
        window = window_of([3, 1, 2])
        self.assertEqual(window.percentile(50), 2)
        self.assertEqual(window.values(), (3, 1, 2))


class ErrorTests(unittest.TestCase):
    def test_capacity_type(self):
        for bad in (1.5, "3", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                RingBufferMetricWindow(bad)

    def test_capacity_range(self):
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RingBufferMetricWindow(bad)

    def test_invalid_sample_type(self):
        window = window_of([1], capacity=2)
        for bad in ("2", None, True, 1j):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                window.add(bad)
        self.assertEqual(window.values(), (1,))

    def test_non_finite_sample(self):
        window = RingBufferMetricWindow(2)
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                window.add(bad)
        self.assertEqual(len(window), 0)

    def test_extend_is_all_or_nothing(self):
        window = window_of([1, 2], capacity=2)
        with self.assertRaises(TypeError):
            window.extend([3, "4"])
        with self.assertRaises(ValueError):
            window.extend([3, math.nan])
        self.assertEqual(window.values(), (1, 2))

    def test_empty_window_statistics(self):
        window = RingBufferMetricWindow(2)
        for query in (window.min, window.max, window.mean):
            with self.subTest(query=query.__name__), self.assertRaises(ValueError):
                query()
        with self.assertRaises(ValueError):
            window.percentile(50)

    def test_percentile_type(self):
        window = window_of([1])
        for bad in ("50", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                window.percentile(bad)

    def test_percentile_range(self):
        window = window_of([1])
        for bad in (-0.1, 100.1, -1, 101, math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                window.percentile(bad)


if __name__ == "__main__":
    unittest.main()
