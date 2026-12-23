import math
import unittest

from repo_ready.zscore_outlier_flagger_s23p1 import (
    flag_outliers,
    population_mean,
    population_std,
    z_scores,
)


class TestStats(unittest.TestCase):
    def test_mean_std(self) -> None:
        data = [2, 4, 4, 4, 5, 5, 7, 9]
        self.assertEqual(population_mean(data), 5.0)
        self.assertEqual(population_std(data), 2.0)

    def test_single_value(self) -> None:
        self.assertEqual(population_std([3]), 0.0)
        self.assertEqual(z_scores([3]), [0.0])

    def test_zero_variance(self) -> None:
        self.assertEqual(z_scores([5, 5, 5]), [0.0, 0.0, 0.0])
        self.assertEqual(flag_outliers([5.5, 5.5], 0), [False, False])

    def test_constant_float_series(self) -> None:
        self.assertEqual(population_mean([0.1] * 3), 0.1)
        self.assertEqual(population_std([0.1] * 3), 0.0)
        self.assertEqual(z_scores([0.1] * 3), [0.0] * 3)
        self.assertEqual(flag_outliers([0.1] * 3, 0.5), [False] * 3)

    def test_z_scores(self) -> None:
        self.assertEqual(z_scores([1, 3]), [-1.0, 1.0])

    def test_accepts_generator(self) -> None:
        self.assertEqual(population_mean(x for x in (1, 2, 3)), 2.0)


class TestFlags(unittest.TestCase):
    def test_flags(self) -> None:
        data = [10] * 9 + [100]
        self.assertEqual(flag_outliers(data, 2.5), [False] * 9 + [True])

    def test_default_threshold_none(self) -> None:
        self.assertEqual(flag_outliers([1, 2, 3]), [False] * 3)

    def test_threshold_strict(self) -> None:
        self.assertEqual(flag_outliers([1, 3], 1.0), [False, False])
        self.assertEqual(flag_outliers([1, 3], 0.5), [True, True])

    def test_deterministic(self) -> None:
        d = [1.5, 2.5, 9.0, 3.0]
        self.assertEqual(z_scores(d), z_scores(d))


class TestErrors(unittest.TestCase):
    def test_empty(self) -> None:
        for fn in (population_mean, population_std, z_scores, flag_outliers):
            with self.assertRaises(ValueError):
                fn([])

    def test_bad_items(self) -> None:
        for bad in (True, "1", None, 1j):
            with self.assertRaises(TypeError):
                z_scores([1, bad])  # type: ignore[list-item]
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                z_scores([1, bad])

    def test_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            population_mean(5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            population_mean("123")

    def test_bad_threshold(self) -> None:
        with self.assertRaises(ValueError):
            flag_outliers([1, 2], -1)
        with self.assertRaises(ValueError):
            flag_outliers([1, 2], math.nan)
        with self.assertRaises(TypeError):
            flag_outliers([1, 2], "3")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            flag_outliers([1, 2], True)


if __name__ == "__main__":
    unittest.main()
