import math
import unittest

from repo_ready.zscore_outlier_flagger_m23p1 import (
    DEFAULT_THRESHOLD,
    OutlierReport,
    flag_outliers,
    population_mean,
    population_stddev,
    zscores,
)

# Classic population example: mean 5, stddev 2.
SAMPLE = [2, 4, 4, 4, 5, 5, 7, 9]


class TestPopulationMean(unittest.TestCase):
    def test_mean_of_ints(self) -> None:
        self.assertEqual(population_mean(SAMPLE), 5.0)

    def test_mean_of_floats(self) -> None:
        self.assertAlmostEqual(population_mean([0.1, 0.2, 0.3]), 0.2)

    def test_single_value(self) -> None:
        self.assertEqual(population_mean([42]), 42.0)

    def test_negative_values(self) -> None:
        self.assertEqual(population_mean([-3, -1, 1, 3]), 0.0)

    def test_returns_float(self) -> None:
        self.assertIsInstance(population_mean([1, 2]), float)

    def test_accepts_tuple(self) -> None:
        self.assertEqual(population_mean((1, 2, 3)), 2.0)

    def test_order_independent(self) -> None:
        values = [1e16, 1.0, -1e16, 3.0]
        self.assertEqual(population_mean(values), population_mean(list(reversed(values))))
        self.assertEqual(population_mean(values), 1.0)


class TestPopulationStddev(unittest.TestCase):
    def test_stddev_of_sample(self) -> None:
        self.assertEqual(population_stddev(SAMPLE), 2.0)

    def test_population_not_sample_variance(self) -> None:
        # Sample stddev of [1, 3] would be sqrt(2); population is 1.
        self.assertEqual(population_stddev([1, 3]), 1.0)

    def test_zero_variance(self) -> None:
        self.assertEqual(population_stddev([7, 7, 7]), 0.0)

    def test_single_value_is_zero(self) -> None:
        self.assertEqual(population_stddev([3.5]), 0.0)

    def test_shift_invariant(self) -> None:
        self.assertAlmostEqual(
            population_stddev([x + 1000 for x in SAMPLE]), population_stddev(SAMPLE)
        )


class TestZscores(unittest.TestCase):
    def test_sample_zscores(self) -> None:
        self.assertEqual(zscores(SAMPLE), (-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0))

    def test_zero_variance_gives_zeros(self) -> None:
        self.assertEqual(zscores([4, 4, 4, 4]), (0.0, 0.0, 0.0, 0.0))

    def test_single_value(self) -> None:
        self.assertEqual(zscores([9]), (0.0,))

    def test_zscores_sum_to_zero(self) -> None:
        self.assertAlmostEqual(math.fsum(zscores([1.5, 2.5, 10.0, -4.0])), 0.0)

    def test_returns_tuple_preserving_length(self) -> None:
        result = zscores([1, 2, 3, 4, 5])
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 5)

    def test_deterministic(self) -> None:
        values = [0.3, 1.7, -2.2, 9.9, 4.4]
        self.assertEqual(zscores(values), zscores(list(values)))


class TestFlagOutliers(unittest.TestCase):
    def test_default_threshold(self) -> None:
        self.assertEqual(DEFAULT_THRESHOLD, 3.0)
        report = flag_outliers(SAMPLE)
        self.assertEqual(report.threshold, 3.0)
        self.assertEqual(report.outlier_indices, ())

    def test_flags_extreme_value(self) -> None:
        values = [0] * 10 + [100]
        report = flag_outliers(values)
        self.assertEqual(report.flags, (False,) * 10 + (True,))
        self.assertEqual(report.outlier_indices, (10,))
        self.assertAlmostEqual(report.zscores[-1], math.sqrt(10))

    def test_report_fields(self) -> None:
        report = flag_outliers(SAMPLE, threshold=1.0)
        self.assertIsInstance(report, OutlierReport)
        self.assertEqual(report.mean, 5.0)
        self.assertEqual(report.stddev, 2.0)
        self.assertEqual(report.threshold, 1.0)
        self.assertEqual(report.zscores, zscores(SAMPLE))
        self.assertEqual(report.outlier_indices, (0, 7))

    def test_threshold_is_strict(self) -> None:
        # z = -1.5 sits exactly on the threshold and is not flagged.
        report = flag_outliers(SAMPLE, threshold=1.5)
        self.assertEqual(report.outlier_indices, (7,))

    def test_flags_both_tails(self) -> None:
        values = [-50] + [0] * 20 + [50]
        self.assertEqual(flag_outliers(values).outlier_indices, (0, 21))

    def test_integer_threshold_accepted(self) -> None:
        report = flag_outliers(SAMPLE, threshold=1)
        self.assertEqual(report.threshold, 1.0)
        self.assertIsInstance(report.threshold, float)

    def test_zero_variance_flags_nothing(self) -> None:
        report = flag_outliers([5.0] * 6, threshold=0.5)
        self.assertEqual(report.mean, 5.0)
        self.assertEqual(report.stddev, 0.0)
        self.assertEqual(report.zscores, (0.0,) * 6)
        self.assertEqual(report.flags, (False,) * 6)
        self.assertEqual(report.outlier_indices, ())

    def test_single_value_not_flagged(self) -> None:
        self.assertEqual(flag_outliers([1.0]).flags, (False,))

    def test_report_is_frozen(self) -> None:
        report = flag_outliers(SAMPLE)
        with self.assertRaises(AttributeError):
            report.mean = 0.0  # type: ignore[misc]

    def test_deterministic(self) -> None:
        values = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
        self.assertEqual(flag_outliers(values, 1.0), flag_outliers(values, 1.0))

    def test_input_not_mutated(self) -> None:
        values = [3, 1, 2]
        flag_outliers(values)
        self.assertEqual(values, [3, 1, 2])


class TestInvalidInput(unittest.TestCase):
    FUNCTIONS = (population_mean, population_stddev, zscores, flag_outliers)

    def test_empty_series(self) -> None:
        for func in self.FUNCTIONS:
            with self.subTest(func=func.__name__):
                with self.assertRaisesRegex(ValueError, "must not be empty"):
                    func([])

    def test_non_sequence(self) -> None:
        for bad in (None, 5, 1.5, {1, 2}, iter([1, 2]), {"a": 1}):
            for func in self.FUNCTIONS:
                with self.subTest(func=func.__name__, bad=bad):
                    with self.assertRaisesRegex(TypeError, "must be a sequence"):
                        func(bad)  # type: ignore[arg-type]

    def test_string_like_rejected(self) -> None:
        for bad in ("123", b"123", bytearray(b"123")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "must be a sequence"):
                    zscores(bad)  # type: ignore[arg-type]

    def test_non_numeric_element(self) -> None:
        for bad in ("1", None, [1], complex(1, 0)):
            for func in self.FUNCTIONS:
                with self.subTest(func=func.__name__, bad=bad):
                    with self.assertRaisesRegex(TypeError, r"values\[1\] must be an int or float"):
                        func([1, bad, 3])  # type: ignore[list-item]

    def test_bool_element_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"values\[0\].*got bool"):
            population_mean([True, 2])  # type: ignore[list-item]

    def test_non_finite_element(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            for func in self.FUNCTIONS:
                with self.subTest(func=func.__name__, bad=bad):
                    with self.assertRaisesRegex(ValueError, r"values\[2\] must be finite"):
                        func([1.0, 2.0, bad])

    def test_threshold_wrong_type(self) -> None:
        for bad in ("3", None, True, [3]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "threshold must be an int or float"):
                    flag_outliers(SAMPLE, threshold=bad)  # type: ignore[arg-type]

    def test_threshold_out_of_range(self) -> None:
        for bad in (0, 0.0, -1.0, math.nan, math.inf):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "positive finite"):
                    flag_outliers(SAMPLE, threshold=bad)

    def test_series_validated_before_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            flag_outliers([], threshold=-1.0)


if __name__ == "__main__":
    unittest.main()
