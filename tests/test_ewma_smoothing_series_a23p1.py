import math
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.ewma_smoothing_series_a23p1 import (
    ewma_final,
    ewma_series,
    validate_alpha,
)


class TestEwmaSeries(unittest.TestCase):
    def test_basic_half_alpha(self) -> None:
        self.assertEqual(ewma_series([2, 4, 8], 0.5), [2.0, 3.0, 5.5])

    def test_matches_recurrence(self) -> None:
        values = [3.0, -1.5, 7.25, 0.0, 10.0]
        alpha = 0.3
        expected = [values[0]]
        for value in values[1:]:
            expected.append(alpha * value + (1 - alpha) * expected[-1])
        result = ewma_series(values, alpha)
        self.assertEqual(len(result), len(values))
        for got, want in zip(result, expected):
            self.assertAlmostEqual(got, want, places=12)

    def test_alpha_one_returns_input_as_floats(self) -> None:
        result = ewma_series([1, 2, 3], 1)
        self.assertEqual(result, [1.0, 2.0, 3.0])
        self.assertTrue(all(isinstance(item, float) for item in result))

    def test_small_alpha_stays_near_start(self) -> None:
        result = ewma_series([0.0, 100.0], 1e-6)
        self.assertAlmostEqual(result[1], 1e-4, places=12)

    def test_constant_series_is_unchanged(self) -> None:
        self.assertEqual(ewma_series([5, 5, 5, 5], 0.2), [5.0, 5.0, 5.0, 5.0])

    def test_empty_returns_empty(self) -> None:
        self.assertEqual(ewma_series([], 0.5), [])

    def test_single_value(self) -> None:
        self.assertEqual(ewma_series([42], 0.1), [42.0])

    def test_initial_seeds_state(self) -> None:
        self.assertEqual(ewma_series([10, 10], 0.5, initial=0), [5.0, 7.5])

    def test_initial_with_empty_values(self) -> None:
        self.assertEqual(ewma_series([], 0.5, initial=3.0), [])

    def test_accepts_tuple_and_other_reals(self) -> None:
        result = ewma_series((Fraction(1, 2), 1.5, 2), Fraction(1, 2))
        self.assertEqual(result, [0.5, 1.0, 1.5])

    def test_does_not_mutate_input(self) -> None:
        values = [1.0, 2.0, 3.0]
        ewma_series(values, 0.5)
        self.assertEqual(values, [1.0, 2.0, 3.0])

    def test_deterministic(self) -> None:
        values = [0.1 * i for i in range(50)]
        self.assertEqual(ewma_series(values, 0.37), ewma_series(values, 0.37))


class TestEwmaFinal(unittest.TestCase):
    def test_returns_last_value(self) -> None:
        self.assertEqual(ewma_final([2, 4, 8], 0.5), 5.5)

    def test_with_initial(self) -> None:
        self.assertEqual(ewma_final([10], 0.25, initial=2), 4.0)

    def test_empty_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            ewma_final([], 0.5)


class TestValidation(unittest.TestCase):
    def test_validate_alpha_accepts_bounds(self) -> None:
        self.assertEqual(validate_alpha(1), 1.0)
        self.assertEqual(validate_alpha(0.25), 0.25)

    def test_alpha_out_of_range(self) -> None:
        for alpha in (0, 0.0, -0.1, 1.0000001, 2):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, r"\(0, 1\]"):
                    ewma_series([1.0], alpha)

    def test_alpha_non_finite(self) -> None:
        for alpha in (math.nan, math.inf, -math.inf):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "finite"):
                    validate_alpha(alpha)

    def test_alpha_wrong_type(self) -> None:
        for alpha in (True, False, "0.5", None, [0.5], complex(0.5, 0)):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(TypeError, "alpha"):
                    ewma_series([1.0], alpha)  # type: ignore[arg-type]

    def test_values_not_sequence(self) -> None:
        for values in ("123", b"123", bytearray(b"1"), None, 5, {1, 2}, iter([1])):
            with self.subTest(values=values):
                with self.assertRaisesRegex(TypeError, "values must be a sequence"):
                    ewma_series(values, 0.5)  # type: ignore[arg-type]

    def test_values_bad_item_type(self) -> None:
        for bad in (True, "1", None, complex(1, 0), Decimal("1")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, r"values\[1\]"):
                    ewma_series([1.0, bad], 0.5)  # type: ignore[list-item]

    def test_values_non_finite(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, r"values\[2\] must be finite"):
                    ewma_series([1.0, 2.0, bad], 0.5)

    def test_initial_invalid(self) -> None:
        with self.assertRaisesRegex(TypeError, "initial"):
            ewma_series([1.0], 0.5, initial="0")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "initial"):
            ewma_series([1.0], 0.5, initial=False)
        with self.assertRaisesRegex(ValueError, "initial must be finite"):
            ewma_series([1.0], 0.5, initial=math.nan)

    def test_alpha_checked_before_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "alpha"):
            ewma_series([math.nan], 0)


if __name__ == "__main__":
    unittest.main()
