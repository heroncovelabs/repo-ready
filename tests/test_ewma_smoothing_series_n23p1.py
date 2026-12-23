import math
import unittest
from fractions import Fraction

from repo_ready.ewma_smoothing_series_n23p1 import ewma, ewma_last, validate_alpha


class TestValidateAlpha(unittest.TestCase):
    def test_accepts_values_in_half_open_interval(self) -> None:
        for alpha in (1, 1.0, 0.5, 1e-9, Fraction(1, 3)):
            with self.subTest(alpha=alpha):
                self.assertEqual(validate_alpha(alpha), float(alpha))
                self.assertIsInstance(validate_alpha(alpha), float)

    def test_rejects_out_of_range(self) -> None:
        for alpha in (0, 0.0, -0.0, -0.1, 1.0000001, 2):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, r"\(0, 1\]"):
                    validate_alpha(alpha)

    def test_rejects_non_finite(self) -> None:
        for alpha in (math.nan, math.inf, -math.inf):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "finite"):
                    validate_alpha(alpha)

    def test_rejects_non_real(self) -> None:
        for alpha in (True, False, "0.5", None, 0.5j, [0.5]):
            with self.subTest(alpha=alpha):
                with self.assertRaises(TypeError):
                    validate_alpha(alpha)  # type: ignore[arg-type]


class TestEwma(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(ewma([1, 2, 3, 4], 0.5), [1.0, 1.5, 2.25, 3.125])

    def test_alpha_one_returns_input(self) -> None:
        self.assertEqual(ewma([3, -1, 7.5], 1), [3.0, -1.0, 7.5])

    def test_matches_recurrence(self) -> None:
        values = [10.0, 12.0, 9.0, 15.0, 11.0]
        alpha = 0.3
        expected = [values[0]]
        for value in values[1:]:
            expected.append(alpha * value + (1 - alpha) * expected[-1])
        self.assertEqual(ewma(values, alpha), expected)

    def test_constant_series_stays_constant(self) -> None:
        self.assertEqual(ewma([4.0] * 5, 0.2), [4.0] * 5)

    def test_initial_seed(self) -> None:
        self.assertEqual(ewma([10, 10], 0.5, initial=0), [5.0, 7.5])
        self.assertEqual(ewma([], 0.5, initial=3.0), [])

    def test_empty_and_single(self) -> None:
        self.assertEqual(ewma([], 0.5), [])
        self.assertEqual(ewma([42], 0.01), [42.0])

    def test_accepts_iterables_and_mixed_reals(self) -> None:
        self.assertEqual(ewma((x for x in [2, 4]), 0.5), [2.0, 3.0])
        self.assertEqual(ewma((1, Fraction(3, 1), 5.0), 0.5), [1.0, 2.0, 3.5])
        self.assertTrue(all(isinstance(v, float) for v in ewma([1, 2], 0.5)))

    def test_does_not_mutate_input(self) -> None:
        values = [1, 2, 3]
        ewma(values, 0.5)
        self.assertEqual(values, [1, 2, 3])

    def test_deterministic(self) -> None:
        values = [0.1 * i for i in range(50)]
        self.assertEqual(ewma(values, 0.37), ewma(list(values), 0.37))

    def test_rejects_invalid_alpha(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], 0)
        with self.assertRaises(TypeError):
            ewma([1, 2], True)

    def test_rejects_non_iterable_or_text(self) -> None:
        for values in (5, None, "123", b"12", bytearray(b"1")):
            with self.subTest(values=values):
                with self.assertRaises(TypeError):
                    ewma(values, 0.5)  # type: ignore[arg-type]

    def test_rejects_bad_elements(self) -> None:
        with self.assertRaisesRegex(TypeError, r"values\[1\]"):
            ewma([1, "2"], 0.5)  # type: ignore[list-item]
        with self.assertRaisesRegex(TypeError, r"values\[0\]"):
            ewma([True, 2], 0.5)
        with self.assertRaisesRegex(TypeError, r"values\[0\]"):
            ewma([None], 0.5)  # type: ignore[list-item]
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, r"values\[2\].*finite"):
                    ewma([1, 2, bad], 0.5)

    def test_rejects_bad_initial(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial"):
            ewma([1], 0.5, initial=math.nan)
        with self.assertRaisesRegex(TypeError, "initial"):
            ewma([1], 0.5, initial="0")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "initial"):
            ewma([1], 0.5, initial=False)


class TestEwmaLast(unittest.TestCase):
    def test_returns_final_value(self) -> None:
        self.assertEqual(ewma_last([1, 2, 3, 4], 0.5), 3.125)
        self.assertEqual(ewma_last([10], 0.5, initial=0), 5.0)

    def test_empty_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            ewma_last([], 0.5)

    def test_propagates_validation(self) -> None:
        with self.assertRaises(ValueError):
            ewma_last([1], 1.5)


if __name__ == "__main__":
    unittest.main()
