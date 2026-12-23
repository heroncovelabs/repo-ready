import math
import unittest

from repo_ready.zscore_outlier_flagger_c23p1 import (
    flag_outliers,
    mean,
    population_std,
    zscores,
)


class TestStats(unittest.TestCase):
    def test_mean(self) -> None:
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)

    def test_std(self) -> None:
        self.assertAlmostEqual(population_std([2, 4, 4, 4, 5, 5, 7, 9]), 2.0)

    def test_single_value(self) -> None:
        self.assertEqual(population_std([5]), 0.0)
        self.assertEqual(zscores([5]), [0.0])

    def test_zero_variance(self) -> None:
        self.assertEqual(zscores([3, 3, 3]), [0.0, 0.0, 0.0])
        self.assertEqual(flag_outliers([3, 3, 3]), [False] * 3)

    def test_constant_floats(self) -> None:
        self.assertEqual(population_std([0.1] * 3), 0.0)
        self.assertEqual(zscores([0.1] * 3), [0.0] * 3)
        self.assertEqual(flag_outliers([0.1] * 3, threshold=0.5), [False] * 3)

    def test_zscores(self) -> None:
        z = zscores([1, 3])
        self.assertEqual(z, [-1.0, 1.0])

    def test_flags(self) -> None:
        data = [0] * 20 + [100]
        flags = flag_outliers(data)
        self.assertEqual(flags, [False] * 20 + [True])
        self.assertEqual(flag_outliers([1, 3], threshold=0.5), [True, True])
        self.assertEqual(flag_outliers([1, 3], threshold=1), [False, False])

    def test_negative_outlier(self) -> None:
        self.assertTrue(flag_outliers([-100] + [0] * 20)[0])

    def test_deterministic(self) -> None:
        d = [1.5, 2.5, 9.0]
        self.assertEqual(zscores(d), zscores(tuple(d)))

    def test_errors(self) -> None:
        for fn in (mean, population_std, zscores, flag_outliers):
            with self.assertRaises(ValueError):
                fn([])
            with self.assertRaises(ValueError):
                fn([1, math.nan])
            with self.assertRaises(ValueError):
                fn([math.inf])
            with self.assertRaises(TypeError):
                fn([1, "a"])
            with self.assertRaises(TypeError):
                fn([True])
            with self.assertRaises(TypeError):
                fn("123")
            with self.assertRaises(TypeError):
                fn(5)

    def test_bad_threshold(self) -> None:
        for t in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                flag_outliers([1, 2], threshold=t)
        with self.assertRaises(TypeError):
            flag_outliers([1, 2], threshold="3")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
