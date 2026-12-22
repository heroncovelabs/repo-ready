import unittest

from repo_ready.ring_buffer_metric_window import RingBufferMetricWindow


def window_with(capacity: int, values: list) -> RingBufferMetricWindow:
    window = RingBufferMetricWindow(capacity)
    window.extend(values)
    return window


class TestConstruction(unittest.TestCase):
    def test_new_window_is_empty(self) -> None:
        window = RingBufferMetricWindow(3)
        self.assertEqual(window.capacity, 3)
        self.assertEqual(len(window), 0)
        self.assertFalse(window.is_full())
        self.assertEqual(window.values(), [])

    def test_capacity_must_be_positive(self) -> None:
        for capacity in (0, -1):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    RingBufferMetricWindow(capacity)

    def test_capacity_must_be_int(self) -> None:
        for capacity in (2.0, "3", None, True):
            with self.subTest(capacity=capacity):
                with self.assertRaises(TypeError):
                    RingBufferMetricWindow(capacity)  # type: ignore[arg-type]


class TestPushAndEviction(unittest.TestCase):
    def test_fills_up_to_capacity(self) -> None:
        window = RingBufferMetricWindow(3)
        self.assertIsNone(window.push(1))
        self.assertIsNone(window.push(2))
        self.assertIsNone(window.push(3))
        self.assertTrue(window.is_full())
        self.assertEqual(window.values(), [1, 2, 3])

    def test_overwrites_oldest_and_returns_evicted(self) -> None:
        window = window_with(3, [1, 2, 3])
        self.assertEqual(window.push(4), 1)
        self.assertEqual(window.push(5), 2)
        self.assertEqual(window.values(), [3, 4, 5])
        self.assertEqual(len(window), 3)

    def test_wraps_around_many_times(self) -> None:
        window = window_with(4, list(range(1, 11)))
        self.assertEqual(window.values(), [7, 8, 9, 10])

    def test_capacity_one_keeps_latest(self) -> None:
        window = RingBufferMetricWindow(1)
        self.assertIsNone(window.push(5))
        self.assertEqual(window.push(6), 5)
        self.assertEqual(window.values(), [6])
        self.assertEqual(window.percentile(50), 6)

    def test_extend_accepts_any_iterable(self) -> None:
        window = RingBufferMetricWindow(5)
        window.extend(x * 2 for x in range(3))
        self.assertEqual(window.values(), [0, 2, 4])

    def test_clear_resets_window(self) -> None:
        window = window_with(2, [1, 2, 3])
        window.clear()
        self.assertEqual(len(window), 0)
        self.assertEqual(window.values(), [])
        window.extend([7, 8, 9])
        self.assertEqual(window.values(), [8, 9])

    def test_values_returns_a_copy(self) -> None:
        window = window_with(3, [1, 2])
        window.values().append(99)
        self.assertEqual(window.values(), [1, 2])


class TestInvalidSamples(unittest.TestCase):
    def test_rejects_non_numeric_types(self) -> None:
        window = RingBufferMetricWindow(3)
        for value in ("1", None, True, False, [1], complex(1, 0)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    window.push(value)  # type: ignore[arg-type]
        self.assertEqual(len(window), 0)

    def test_rejects_non_finite_floats(self) -> None:
        window = RingBufferMetricWindow(3)
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    window.push(value)
        self.assertEqual(len(window), 0)

    def test_extend_is_all_or_nothing(self) -> None:
        window = window_with(3, [1, 2, 3])
        with self.assertRaisesRegex(TypeError, r"values\[2\]"):
            window.extend([4, 5, "6"])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, r"values\[0\]"):
            window.extend([float("nan")])
        self.assertEqual(window.values(), [1, 2, 3])


class TestStatistics(unittest.TestCase):
    def test_min_max_mean(self) -> None:
        window = window_with(5, [4, -2, 9, 0, 3.5])
        self.assertEqual(window.min(), -2)
        self.assertEqual(window.max(), 9)
        self.assertEqual(window.mean(), 2.9)

    def test_statistics_follow_the_window(self) -> None:
        window = window_with(3, [100, 1, 2, 3])
        self.assertEqual(window.min(), 1)
        self.assertEqual(window.max(), 3)
        self.assertEqual(window.mean(), 2.0)

    def test_min_max_preserve_sample_type(self) -> None:
        window = window_with(3, [2, 1.0, 3])
        self.assertIsInstance(window.max(), int)
        self.assertIsInstance(window.min(), float)

    def test_mean_is_exact(self) -> None:
        window = window_with(3, [0.1, 0.2, 0.3])
        self.assertEqual(window.mean(), 0.2)
        window = window_with(3, [1e16, 1.0, -1e16])
        self.assertEqual(window.mean(), 1.0 / 3)

    def test_mean_handles_large_ints(self) -> None:
        big = 10**30
        window = window_with(2, [big, big + 2])
        self.assertEqual(window.mean(), float(big + 1))

    def test_mean_is_order_independent(self) -> None:
        values = [1e16, 3.0, -1e16, 0.5, 7.25]
        forward = window_with(5, values).mean()
        backward = window_with(5, list(reversed(values))).mean()
        self.assertEqual(forward, backward)
        self.assertEqual(forward, 10.75 / 5)

    def test_empty_window_raises(self) -> None:
        window = RingBufferMetricWindow(2)
        for stat in (window.min, window.max, window.mean):
            with self.subTest(stat=stat.__name__):
                with self.assertRaisesRegex(ValueError, "empty"):
                    stat()
        with self.assertRaisesRegex(ValueError, "empty"):
            window.percentile(50)


class TestPercentile(unittest.TestCase):
    def setUp(self) -> None:
        # Pushed out of order and wrapped so sorting and eviction both matter.
        self.window = window_with(5, [999, 35, 20, 15, 50, 40])

    def test_nearest_rank_textbook_values(self) -> None:
        expected = {0: 15, 5: 15, 20: 15, 30: 20, 40: 20, 50: 35, 75: 40, 100: 50}
        for p, value in expected.items():
            with self.subTest(p=p):
                self.assertEqual(self.window.percentile(p), value)

    def test_accepts_float_percentiles(self) -> None:
        self.assertEqual(self.window.percentile(20.0), 15)
        self.assertEqual(self.window.percentile(20.5), 20)
        self.assertEqual(self.window.percentile(99.9), 50)

    def test_rank_uses_exact_arithmetic(self) -> None:
        window = window_with(100, list(range(1, 101)))
        for p in range(1, 101):
            with self.subTest(p=p):
                self.assertEqual(window.percentile(p), p)

    def test_does_not_reorder_window(self) -> None:
        before = self.window.values()
        self.window.percentile(50)
        self.assertEqual(self.window.values(), before)

    def test_duplicates(self) -> None:
        window = window_with(4, [7, 7, 7, 1])
        self.assertEqual(window.percentile(25), 1)
        self.assertEqual(window.percentile(26), 7)

    def test_out_of_range_percentile(self) -> None:
        for p in (-0.1, 100.01, -5, 101):
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    self.window.percentile(p)

    def test_invalid_percentile_type(self) -> None:
        for p in ("50", None, True):
            with self.subTest(p=p):
                with self.assertRaises(TypeError):
                    self.window.percentile(p)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.window.percentile(float("nan"))


if __name__ == "__main__":
    unittest.main()
