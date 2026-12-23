import unittest

from repo_ready.ewma_smoothing_series_m23p1 import ewma


class TestEwmaResults(unittest.TestCase):
    def test_alpha_one_reproduces_input(self) -> None:
        self.assertEqual(ewma([1, 2, 3.5, -4], 1), [1.0, 2.0, 3.5, -4.0])

    def test_half_alpha_hand_computed(self) -> None:
        # s = 1, 0.5*2+0.5*1=1.5, 0.5*3+0.5*1.5=2.25, 0.5*4+0.5*2.25=3.125
        self.assertEqual(ewma([1, 2, 3, 4], 0.5), [1.0, 1.5, 2.25, 3.125])

    def test_quarter_alpha_step_down(self) -> None:
        # s = 4, 0.25*0+0.75*4=3.0
        self.assertEqual(ewma([4, 0], 0.25), [4.0, 3.0])

    def test_constant_sequence_stays_constant(self) -> None:
        self.assertEqual(ewma([4, 4, 4, 4], 0.25), [4.0, 4.0, 4.0, 4.0])

    def test_single_value_returned_unchanged(self) -> None:
        self.assertEqual(ewma([7.5], 0.1), [7.5])

    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(ewma([], 0.5), [])

    def test_generator_input_accepted(self) -> None:
        values = (x for x in (0, 10))
        self.assertEqual(ewma(values, 0.5), [0.0, 5.0])

    def test_output_is_float_and_same_length(self) -> None:
        result = ewma([1, 2, 3], 1)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(isinstance(v, float) for v in result))

    def test_deterministic_repeated_calls(self) -> None:
        values = [3, 1, 4, 1, 5, 9, 2, 6]
        self.assertEqual(ewma(values, 0.3), ewma(values, 0.3))

    def test_input_not_mutated(self) -> None:
        values = [1, 2, 3]
        ewma(values, 0.5)
        self.assertEqual(values, [1, 2, 3])

    def test_small_alpha_boundary_accepted(self) -> None:
        result = ewma([1.0, 0.0], 1e-12)
        self.assertEqual(result[0], 1.0)
        self.assertAlmostEqual(result[1], 1.0 - 1e-12)


class TestEwmaAlphaValidation(unittest.TestCase):
    def test_alpha_out_of_range_raises_value_error(self) -> None:
        for alpha in (0, 0.0, -0.1, -1, 1.0001, 2, float("nan"), float("inf")):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                ewma([1, 2], alpha)

    def test_alpha_wrong_type_raises_type_error(self) -> None:
        for alpha in (True, False, "0.5", None, [0.5]):
            with self.subTest(alpha=alpha), self.assertRaises(TypeError):
                ewma([1, 2], alpha)  # type: ignore[arg-type]

    def test_alpha_validated_even_for_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            ewma([], 0)


class TestEwmaValueValidation(unittest.TestCase):
    def test_non_finite_value_raises_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                ewma([1, bad], 0.5)

    def test_non_numeric_value_raises_type_error(self) -> None:
        for bad in ("1", None, [1], True):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                ewma([1, bad], 0.5)  # type: ignore[list-item]

    def test_error_names_offending_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "index 2"):
            ewma([1, 2, float("nan")], 0.5)


if __name__ == "__main__":
    unittest.main()
