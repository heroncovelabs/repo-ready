import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.zscore_outlier_flagger_n23p1 import (
    DEFAULT_THRESHOLD,
    SeriesStats,
    ZScoreFlag,
    flag_zscore_outliers,
    population_mean,
    population_stdev,
    series_stats,
)

CLASSIC = [2, 4, 4, 4, 5, 5, 7, 9]


class TestPopulationMean(unittest.TestCase):
    def test_classic_series(self) -> None:
        self.assertEqual(population_mean(CLASSIC), 5.0)

    def test_mixed_int_and_float(self) -> None:
        self.assertEqual(population_mean([1, 2.5]), 1.75)

    def test_single_value(self) -> None:
        self.assertEqual(population_mean([-4]), -4.0)

    def test_generator_input(self) -> None:
        self.assertEqual(population_mean(x for x in (1, 2, 3)), 2.0)

    def test_zero_variance_returns_exact_value(self) -> None:
        self.assertEqual(population_mean([0.1, 0.1, 0.1]), 0.1)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            population_mean([])

    def test_malformed_values_raise(self) -> None:
        for bad in ("3", None, True, False, [1], math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                population_mean([1, bad])


class TestPopulationStdev(unittest.TestCase):
    def test_classic_series(self) -> None:
        self.assertEqual(population_stdev(CLASSIC), 2.0)

    def test_mixed_int_and_float(self) -> None:
        self.assertEqual(population_stdev([1, 2.5]), 0.75)

    def test_zero_variance_is_exactly_zero(self) -> None:
        self.assertEqual(population_stdev([3, 3, 3]), 0.0)
        self.assertEqual(population_stdev([0.1] * 3), 0.0)

    def test_single_value_is_zero(self) -> None:
        self.assertEqual(population_stdev([42]), 0.0)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            population_stdev([])

    def test_malformed_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            population_stdev([1, "x"])
        with self.assertRaises(ValueError):
            population_stdev([math.nan])


class TestSeriesStats(unittest.TestCase):
    def test_returns_count_mean_and_stdev(self) -> None:
        self.assertEqual(series_stats(CLASSIC), SeriesStats(count=8, mean=5.0, stdev=2.0))

    def test_zero_variance(self) -> None:
        self.assertEqual(series_stats([7, 7]), SeriesStats(count=2, mean=7.0, stdev=0.0))

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            series_stats([])

    def test_frozen(self) -> None:
        stats = series_stats([1])
        with self.assertRaises(FrozenInstanceError):
            stats.mean = 2.0  # type: ignore[misc]


class TestFlagZScoreOutliers(unittest.TestCase):
    def test_flags_outlier_with_exact_z_scores(self) -> None:
        flags = flag_zscore_outliers(CLASSIC, threshold=1.5)
        self.assertEqual([f.index for f in flags], list(range(8)))
        self.assertEqual([f.z_score for f in flags], [-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0])
        self.assertEqual([f.is_outlier for f in flags], [False] * 7 + [True])
        self.assertEqual(flags[-1], ZScoreFlag(index=7, value=9.0, z_score=2.0, is_outlier=True))

    def test_threshold_boundary_is_not_flagged(self) -> None:
        # z of the value 2 is exactly -1.5; abs(-1.5) > 1.5 is False.
        flags = flag_zscore_outliers(CLASSIC, threshold=1.5)
        self.assertFalse(flags[0].is_outlier)
        self.assertTrue(flag_zscore_outliers(CLASSIC, threshold=1.4)[0].is_outlier)

    def test_negative_outlier_is_flagged(self) -> None:
        values = [10, 10, 10, 10, 10, 10, 10, 10, 10, -70]
        flags = flag_zscore_outliers(values, threshold=2.5)
        self.assertEqual([f.index for f in flags if f.is_outlier], [9])
        self.assertLess(flags[9].z_score, -2.5)

    def test_default_threshold_is_three(self) -> None:
        self.assertEqual(DEFAULT_THRESHOLD, 3.0)
        values = [0] * 9 + [10]
        flags = flag_zscore_outliers(values)
        self.assertEqual(flags[-1].z_score, 3.0)
        self.assertFalse(flags[-1].is_outlier)
        self.assertTrue(flag_zscore_outliers(values, threshold=2.9)[-1].is_outlier)

    def test_zero_variance_series_has_no_outliers(self) -> None:
        flags = flag_zscore_outliers([5, 5, 5], threshold=0.5)
        self.assertEqual([f.z_score for f in flags], [0.0, 0.0, 0.0])
        self.assertEqual([f.is_outlier for f in flags], [False, False, False])

    def test_zero_variance_float_series_has_no_outliers(self) -> None:
        flags = flag_zscore_outliers([0.1] * 4, threshold=0.001)
        self.assertTrue(all(f.z_score == 0.0 and not f.is_outlier for f in flags))

    def test_single_value_is_not_flagged(self) -> None:
        (flag,) = flag_zscore_outliers([123.0])
        self.assertEqual(flag, ZScoreFlag(index=0, value=123.0, z_score=0.0, is_outlier=False))

    def test_output_is_in_input_order_and_deterministic(self) -> None:
        values = [9, 2, 4, 4, 4, 5, 5, 7]
        first = flag_zscore_outliers(values, threshold=1.5)
        second = flag_zscore_outliers(values, threshold=1.5)
        self.assertEqual(first, second)
        self.assertEqual([f.value for f in first], [float(v) for v in values])
        self.assertTrue(first[0].is_outlier)

    def test_empty_series_raises(self) -> None:
        with self.assertRaises(ValueError):
            flag_zscore_outliers([])

    def test_malformed_values_raise(self) -> None:
        for bad in ("1", None, True, math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                flag_zscore_outliers([1, 2, bad])

    def test_invalid_threshold_raises(self) -> None:
        for bad in (0, -1, 0.0, math.nan, math.inf, "3", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                flag_zscore_outliers([1, 2, 3], threshold=bad)

    def test_threshold_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            flag_zscore_outliers([1, 2, 3], 2.0)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
