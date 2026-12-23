import math
import unittest

from repo_ready.ewma_smoothing_series_a23p2_d23m2_090 import ewma, ewma_last


class TestEwma(unittest.TestCase):
    def test_basic_series(self) -> None:
        self.assertEqual(ewma([10, 20, 30], 0.5), [10.0, 15.0, 22.5])

    def test_seeds_with_first_value(self) -> None:
        self.assertEqual(ewma([4.0, 8.0], 0.25), [4.0, 5.0])

    def test_matches_recurrence(self) -> None:
        values = [3.0, -1.5, 7.25, 0.0, 2.0]
        alpha = 0.3
        expected = [values[0]]
        for value in values[1:]:
            expected.append(alpha * value + (1 - alpha) * expected[-1])
        result = ewma(values, alpha)
        self.assertEqual(len(result), len(values))
        for got, want in zip(result, expected):
            self.assertAlmostEqual(got, want, places=12)

    def test_alpha_one_returns_input(self) -> None:
        self.assertEqual(ewma([1, -2, 3.5], 1), [1.0, -2.0, 3.5])

    def test_tiny_alpha_stays_near_first_value(self) -> None:
        result = ewma([100, 0, 0], 1e-9)
        self.assertAlmostEqual(result[-1], 100.0, places=5)

    def test_constant_series_is_unchanged(self) -> None:
        self.assertEqual(ewma([5, 5, 5, 5], 0.4), [5.0, 5.0, 5.0, 5.0])

    def test_empty_input(self) -> None:
        self.assertEqual(ewma([], 0.5), [])

    def test_single_value(self) -> None:
        self.assertEqual(ewma([7], 0.2), [7.0])

    def test_returns_floats(self) -> None:
        self.assertTrue(all(type(item) is float for item in ewma([1, 2, 3], 0.5)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(ewma((x for x in [2, 4]), 0.5), [2.0, 3.0])

    def test_does_not_mutate_input(self) -> None:
        values = [1, 2, 3]
        ewma(values, 0.5)
        self.assertEqual(values, [1, 2, 3])

    def test_is_deterministic(self) -> None:
        values = [0.1, 0.7, 0.3, 0.9, 0.2]
        self.assertEqual(ewma(values, 0.37), ewma(values, 0.37))


class TestEwmaErrors(unittest.TestCase):
    def test_alpha_out_of_range(self) -> None:
        for alpha in (0, 0.0, -0.1, 1.0000001, 2):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                ewma([1, 2], alpha)

    def test_alpha_not_finite(self) -> None:
        for alpha in (math.nan, math.inf, -math.inf):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                ewma([1, 2], alpha)

    def test_alpha_wrong_type(self) -> None:
        for alpha in (True, "0.5", None, [0.5]):
            with self.subTest(alpha=alpha), self.assertRaises(TypeError):
                ewma([1, 2], alpha)  # type: ignore[arg-type]

    def test_alpha_validated_for_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            ewma([], 0)

    def test_non_numeric_value(self) -> None:
        for bad in ("1", None, True, [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError) as ctx:
                ewma([1, bad], 0.5)  # type: ignore[list-item]
            self.assertIn("values[1]", str(ctx.exception))

    def test_non_finite_value(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as ctx:
                ewma([1.0, 2.0, bad], 0.5)
            self.assertIn("values[2]", str(ctx.exception))

    def test_values_not_iterable(self) -> None:
        with self.assertRaises(TypeError):
            ewma(5, 0.5)  # type: ignore[arg-type]


class TestEwmaLast(unittest.TestCase):
    def test_returns_final_value(self) -> None:
        self.assertEqual(ewma_last([10, 20, 30], 0.5), 22.5)

    def test_single_value(self) -> None:
        self.assertEqual(ewma_last([3], 0.9), 3.0)

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            ewma_last([], 0.5)

    def test_invalid_alpha_raises(self) -> None:
        with self.assertRaises(ValueError):
            ewma_last([1], 1.5)


if __name__ == "__main__":
    unittest.main()
