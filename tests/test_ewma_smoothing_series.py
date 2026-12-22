import math
import unittest

from repo_ready.ewma_smoothing_series import ewma


class TestHappyPath(unittest.TestCase):
    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(ewma([], 0.5), [])

    def test_single_value_is_unchanged(self) -> None:
        self.assertEqual(ewma([3.0], 0.2), [3.0])

    def test_known_sequence(self) -> None:
        result = ewma([1, 2, 3], 0.5)
        self.assertEqual(result, [1.0, 1.5, 2.25])

    def test_alpha_one_returns_input(self) -> None:
        self.assertEqual(ewma([4, -1, 7.5], 1), [4.0, -1.0, 7.5])

    def test_constant_series_stays_constant(self) -> None:
        result = ewma([2.5] * 5, 0.3)
        for item in result:
            self.assertAlmostEqual(item, 2.5)

    def test_recurrence_matches_definition(self) -> None:
        values = [10, 4, 7, 1, 9]
        alpha = 0.25
        expected = [10.0]
        for x in values[1:]:
            expected.append(alpha * x + (1 - alpha) * expected[-1])
        self.assertEqual(ewma(values, alpha), expected)

    def test_accepts_tuple_and_generator(self) -> None:
        self.assertEqual(ewma((1, 2), 0.5), [1.0, 1.5])
        self.assertEqual(ewma((x for x in (1, 2)), 0.5), [1.0, 1.5])

    def test_output_is_deterministic(self) -> None:
        values = [0.1, 0.7, -0.3, 2.2]
        self.assertEqual(ewma(values, 0.4), ewma(values, 0.4))

    def test_output_is_list_of_floats(self) -> None:
        result = ewma([1, 2], 1)
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(item, float) for item in result))

    def test_small_alpha_is_accepted(self) -> None:
        result = ewma([0, 1], 1e-9)
        self.assertTrue(math.isclose(result[1], 1e-9))

    def test_int_alpha_one_accepted(self) -> None:
        self.assertEqual(ewma([5], 1), [5.0])


class TestAlphaValidation(unittest.TestCase):
    def test_zero_alpha_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], 0)

    def test_negative_alpha_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], -0.1)

    def test_alpha_above_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], 1.0000001)

    def test_nan_alpha_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1], float("nan"))

    def test_infinite_alpha_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1], float("inf"))

    def test_bool_alpha_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1], True)

    def test_string_alpha_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1], "0.5")

    def test_none_alpha_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1], None)

    def test_invalid_alpha_checked_even_for_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            ewma([], 0)


class TestValueValidation(unittest.TestCase):
    def test_nan_value_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "index 1"):
            ewma([1.0, float("nan")], 0.5)

    def test_infinite_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([float("-inf")], 0.5)

    def test_string_value_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "index 0"):
            ewma(["1"], 0.5)

    def test_none_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ewma([1, None], 0.5)

    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ewma([True], 0.5)

    def test_error_message_does_not_echo_input(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            ewma(["secret-token"], 0.5)
        self.assertNotIn("secret-token", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
