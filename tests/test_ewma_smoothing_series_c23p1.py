import math
import unittest

from repo_ready.ewma_smoothing_series_c23p1 import ewma, ewma_last


class TestEwmaHappyPath(unittest.TestCase):
    def test_known_series(self) -> None:
        # s0=1, s1=0.5*2+0.5*1=1.5, s2=0.5*3+0.5*1.5=2.25
        self.assertEqual(ewma([1, 2, 3], 0.5), [1.0, 1.5, 2.25])

    def test_alpha_one_returns_input(self) -> None:
        values = [3.0, -1.5, 7.25, 0.0]
        self.assertEqual(ewma(values, 1), values)

    def test_single_value_is_unchanged(self) -> None:
        self.assertEqual(ewma([42], 0.3), [42.0])

    def test_constant_series_stays_constant(self) -> None:
        self.assertEqual(ewma([5, 5, 5, 5], 0.2), [5.0, 5.0, 5.0, 5.0])

    def test_small_alpha_moves_slowly(self) -> None:
        # s1 = 0.1*10 + 0.9*0 = 1.0 ; s2 = 0.1*10 + 0.9*1.0 = 1.9
        result = ewma([0, 10, 10], 0.1)
        self.assertEqual(result[:2], [0.0, 1.0])
        self.assertAlmostEqual(result[2], 1.9)

    def test_accepts_tuple_and_generator(self) -> None:
        expected = [1.0, 1.5, 2.25]
        self.assertEqual(ewma((1, 2, 3), 0.5), expected)
        self.assertEqual(ewma((x for x in (1, 2, 3)), 0.5), expected)

    def test_output_is_always_float(self) -> None:
        result = ewma([1, 2, 3], 1)
        for item in result:
            self.assertIsInstance(item, float)

    def test_returns_new_list_and_does_not_mutate_input(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = ewma(values, 0.5)
        self.assertEqual(values, [1.0, 2.0, 3.0])
        self.assertIsNot(result, values)

    def test_accepts_integer_alpha_one_and_fraction_alpha(self) -> None:
        self.assertEqual(ewma([2.0, 4.0], 1), [2.0, 4.0])
        self.assertEqual(ewma([2.0, 4.0], 0.25), [2.0, 2.5])

    def test_deterministic_repeated_calls(self) -> None:
        values = [0.1 * i for i in range(50)]
        self.assertEqual(ewma(values, 0.37), ewma(values, 0.37))

    def test_smallest_positive_alpha_is_accepted(self) -> None:
        result = ewma([0.0, 1.0], 1e-12)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[1], 1e-12)


class TestEwmaEdgeCases(unittest.TestCase):
    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(ewma([], 0.5), [])

    def test_empty_generator_returns_empty_list(self) -> None:
        self.assertEqual(ewma(iter([]), 0.5), [])

    def test_negative_values_are_supported(self) -> None:
        self.assertEqual(ewma([-1, -3], 0.5), [-1.0, -2.0])

    def test_very_large_finite_values(self) -> None:
        result = ewma([1e308, 1e308], 0.5)
        self.assertEqual(result, [1e308, 1e308])

    def test_length_matches_input(self) -> None:
        for n in (1, 2, 7, 100):
            with self.subTest(n=n):
                self.assertEqual(len(ewma(range(n), 0.4)), n)


class TestEwmaLast(unittest.TestCase):
    def test_returns_final_smoothed_value(self) -> None:
        self.assertEqual(ewma_last([1, 2, 3], 0.5), 2.25)

    def test_single_value(self) -> None:
        self.assertEqual(ewma_last([7], 0.9), 7.0)

    def test_matches_last_element_of_ewma(self) -> None:
        values = [3, 1, 4, 1, 5, 9, 2, 6]
        self.assertEqual(ewma_last(values, 0.3), ewma(values, 0.3)[-1])

    def test_empty_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            ewma_last([], 0.5)

    def test_invalid_alpha_raises(self) -> None:
        with self.assertRaises(ValueError):
            ewma_last([1.0], 0.0)

    def test_invalid_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            ewma_last([1.0, "x"], 0.5)


class TestEwmaAlphaValidation(unittest.TestCase):
    def test_rejects_alpha_zero(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1.0], 0)

    def test_rejects_alpha_negative(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1.0], -0.5)

    def test_rejects_alpha_above_one(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1.0], 1.0000001)

    def test_rejects_nan_alpha(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1.0], math.nan)

    def test_rejects_infinite_alpha(self) -> None:
        for alpha in (math.inf, -math.inf):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    ewma([1.0], alpha)

    def test_rejects_bool_alpha(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1.0], True)

    def test_rejects_string_alpha(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1.0], "0.5")

    def test_rejects_none_alpha(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1.0], None)

    def test_alpha_validated_even_for_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            ewma([], 2.0)


class TestEwmaValueValidation(unittest.TestCase):
    def test_rejects_nan_value_with_index(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            ewma([1.0, math.nan, 2.0], 0.5)
        self.assertIn("index 1", str(ctx.exception))

    def test_rejects_infinite_value(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1.0, math.inf], 0.5)

    def test_rejects_bool_value(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1, True], 0.5)

    def test_rejects_string_value(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            ewma(["1", 2], 0.5)
        self.assertIn("index 0", str(ctx.exception))

    def test_rejects_none_value(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1.0, None], 0.5)

    def test_rejects_non_iterable_values(self) -> None:
        with self.assertRaises(TypeError):
            ewma(3.0, 0.5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
