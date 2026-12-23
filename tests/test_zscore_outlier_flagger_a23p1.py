import json
import math
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.zscore_outlier_flagger_a23p1 import (
    DEFAULT_THRESHOLD,
    flag_zscore_outliers,
)

# Population mean 5 and population standard deviation 2.
SERIES = [2, 4, 4, 4, 5, 5, 7, 9]


class TestStatistics(unittest.TestCase):
    def test_population_mean_std_and_z_scores(self) -> None:
        summary = flag_zscore_outliers(SERIES)
        self.assertEqual(summary.mean, 5.0)
        self.assertEqual(summary.std_dev, 2.0)
        self.assertEqual(summary.z_scores, (-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0))
        self.assertEqual(summary.values, tuple(float(v) for v in SERIES))

    def test_accepts_fractions_and_generators(self) -> None:
        summary = flag_zscore_outliers(v for v in (Fraction(1, 2), 1.5))
        self.assertEqual(summary.mean, 1.0)
        self.assertEqual(summary.std_dev, 0.5)
        self.assertEqual(summary.z_scores, (-1.0, 1.0))


class TestOutlierFlags(unittest.TestCase):
    def test_default_threshold_flags_extreme_value(self) -> None:
        summary = flag_zscore_outliers([10] * 20 + [100])
        self.assertEqual(summary.threshold, DEFAULT_THRESHOLD)
        self.assertEqual(summary.outlier_indices, (20,))
        self.assertEqual(summary.outlier_flags, (False,) * 20 + (True,))

    def test_flags_both_tails(self) -> None:
        summary = flag_zscore_outliers([-100] + [0] * 30 + [100])
        self.assertEqual(summary.outlier_indices, (0, 31))

    def test_threshold_is_strict(self) -> None:
        self.assertEqual(flag_zscore_outliers(SERIES, threshold=2).outlier_indices, ())
        self.assertEqual(flag_zscore_outliers(SERIES, threshold=1.5).outlier_indices, (7,))
        self.assertEqual(flag_zscore_outliers(SERIES, threshold=1).outlier_indices, (0, 7))


class TestZeroVariance(unittest.TestCase):
    def test_constant_series(self) -> None:
        # 0.1 is inexact in binary; naive summation would leave residual spread.
        for value in (0, 7, -3.5, 0.1, 1e308, 5e-324):
            with self.subTest(value=value):
                summary = flag_zscore_outliers([value] * 3, threshold=1e-9)
                self.assertEqual(summary.mean, float(value))
                self.assertEqual(summary.std_dev, 0.0)
                self.assertEqual(summary.z_scores, (0.0, 0.0, 0.0))
                self.assertEqual(summary.outlier_flags, (False, False, False))

    def test_single_value(self) -> None:
        summary = flag_zscore_outliers([42])
        self.assertEqual(summary.mean, 42.0)
        self.assertEqual(summary.std_dev, 0.0)
        self.assertEqual(summary.z_scores, (0.0,))
        self.assertEqual(summary.outlier_indices, ())


class TestExtremeMagnitudes(unittest.TestCase):
    def test_large_values_do_not_overflow(self) -> None:
        summary = flag_zscore_outliers([1e308, -1e308])
        self.assertEqual(summary.mean, 0.0)
        self.assertEqual(summary.std_dev, 1e308)
        self.assertEqual(summary.z_scores, (1.0, -1.0))

    def test_overflowing_deviation_stays_finite(self) -> None:
        summary = flag_zscore_outliers([1.7e308] * 20 + [-1.7e308])
        self.assertTrue(all(math.isfinite(z) for z in summary.z_scores))
        self.assertAlmostEqual(summary.z_scores[-1], -math.sqrt(20))
        self.assertEqual(summary.outlier_indices, (20,))


class TestValidation(unittest.TestCase):
    def test_rejects_empty_series(self) -> None:
        with self.assertRaises(ValueError):
            flag_zscore_outliers([])

    def test_rejects_non_numbers(self) -> None:
        for bad in ("1", None, True, Decimal("1"), 1j):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                flag_zscore_outliers([1, bad])

    def test_rejects_non_finite_and_oversized_values(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                flag_zscore_outliers([1, bad])

    def test_rejects_bad_thresholds(self) -> None:
        for bad in (0, -1, math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                flag_zscore_outliers(SERIES, threshold=bad)
        with self.assertRaises(TypeError):
            flag_zscore_outliers(SERIES, threshold="3")


class TestSummaryOutput(unittest.TestCase):
    def test_to_dict_is_json_serializable_and_deterministic(self) -> None:
        data = flag_zscore_outliers(SERIES, threshold=1.5).to_dict()
        self.assertEqual(data["outlier_indices"], [7])
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertEqual(data, flag_zscore_outliers(SERIES, threshold=1.5).to_dict())


if __name__ == "__main__":
    unittest.main()
