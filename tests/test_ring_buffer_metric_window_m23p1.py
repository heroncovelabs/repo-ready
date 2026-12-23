import math
import unittest

from repo_ready.ring_buffer_metric_window_m23p1 import RingBufferMetricWindow


def window_of(values: list, capacity: int = 10) -> RingBufferMetricWindow:
    window = RingBufferMetricWindow(capacity)
    window.extend(values)
    return window


class TestStatistics(unittest.TestCase):
    def test_basic_statistics(self) -> None:
        window = window_of([15, 50, 20, 40, 35])
        self.assertEqual(len(window), 5)
        self.assertEqual(window.capacity, 10)
        self.assertEqual(window.min(), 15)
        self.assertEqual(window.max(), 50)
        self.assertEqual(window.mean(), 32.0)

    def test_nearest_rank_percentiles(self) -> None:
        window = window_of([15, 50, 20, 40, 35])
        cases = {0: 15, 5: 15, 20: 15, 30: 20, 40: 20, 50: 35, 95: 50, 100: 50}
        for percent, expected in cases.items():
            with self.subTest(percent=percent):
                self.assertEqual(window.percentile(percent), expected)

    def test_percentile_rank_has_no_float_drift(self) -> None:
        hundred = window_of(list(range(1, 101)), 100)
        self.assertEqual(hundred.percentile(7), 7)
        self.assertEqual(hundred.percentile(7.0), 7)
        thousand = window_of(list(range(1, 1001)), 1000)
        self.assertEqual(thousand.percentile(99.9), 999)
        self.assertEqual(thousand.percentile(99.91), 1000)

    def test_mean_is_exact(self) -> None:
        self.assertEqual(window_of([1e16, 1.0, -1e16]).mean(), 1 / 3)
        self.assertEqual(window_of([1e308, 1e308]).mean(), 1e308)

    def test_large_integers_stay_exact(self) -> None:
        big = 2**60
        window = window_of([big + 1, big])
        self.assertEqual(window.min(), big)
        self.assertEqual(window.max(), big + 1)
        self.assertEqual(window.percentile(100), big + 1)

    def test_mean_overflow(self) -> None:
        with self.assertRaises(OverflowError):
            window_of([10**400]).mean()

    def test_single_sample(self) -> None:
        window = window_of([-2.5], 1)
        self.assertEqual(
            (window.min(), window.max(), window.mean(), window.percentile(0)),
            (-2.5, -2.5, -2.5, -2.5),
        )
        self.assertEqual(window.percentile(100), -2.5)


class TestEviction(unittest.TestCase):
    def test_oldest_samples_are_evicted(self) -> None:
        window = window_of([100, 1, 4, 2], 3)
        self.assertEqual(window.values(), (1, 4, 2))
        self.assertEqual(len(window), 3)
        self.assertEqual(window.max(), 4)
        self.assertEqual(window.mean(), 7 / 3)
        self.assertEqual(window.percentile(50), 2)

    def test_multiple_wraps(self) -> None:
        window = RingBufferMetricWindow(3)
        for value in range(10):
            window.add(value)
        self.assertEqual(window.values(), (7, 8, 9))
        self.assertEqual(window.min(), 7)

    def test_capacity_one_keeps_latest(self) -> None:
        self.assertEqual(window_of([1, 2, 3], 1).values(), (3,))

    def test_extend_accepts_generator(self) -> None:
        window = RingBufferMetricWindow(2)
        window.extend(value for value in (1, 2, 3))
        self.assertEqual(window.values(), (2, 3))

    def test_queries_do_not_mutate(self) -> None:
        window = window_of([3, 1, 2], 3)
        window.percentile(50)
        window.add(4)
        self.assertEqual(window.values(), (1, 2, 4))


class TestInvalidInput(unittest.TestCase):
    def test_invalid_capacity(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RingBufferMetricWindow(bad)
        for bad in (1.0, True, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                RingBufferMetricWindow(bad)  # type: ignore[arg-type]

    def test_invalid_samples(self) -> None:
        window = window_of([1])
        for bad in (True, "1", None, 1j):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                window.add(bad)  # type: ignore[arg-type]
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                window.add(bad)
        self.assertEqual(window.values(), (1,))

    def test_extend_is_atomic(self) -> None:
        window = window_of([1, 2], 2)
        with self.assertRaises(ValueError):
            window.extend([3, math.nan])
        with self.assertRaises(TypeError):
            window.extend([3, "4"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            window.extend(5)  # type: ignore[arg-type]
        self.assertEqual(window.values(), (1, 2))

    def test_empty_window_queries(self) -> None:
        window = RingBufferMetricWindow(3)
        window.extend([])
        self.assertEqual(len(window), 0)
        self.assertEqual(window.values(), ())
        for query in (window.min, window.max, window.mean):
            with self.assertRaises(ValueError):
                query()
        with self.assertRaises(ValueError):
            window.percentile(50)

    def test_invalid_percent(self) -> None:
        window = window_of([1])
        for bad in (-0.1, 100.1, -1, 101, math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                window.percentile(bad)
        for bad in (True, "50", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                window.percentile(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
