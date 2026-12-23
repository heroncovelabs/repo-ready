import unittest

from repo_ready.ewma_smoothing_series_a23p2 import ewma


class TestEwmaHappyPath(unittest.TestCase):
    def test_alpha_half_hand_computed(self) -> None:
        # s0=1, s1=0.5*2+0.5*1=1.5, s2=0.5*3+0.5*1.5=2.25
        self.assertEqual(ewma([1, 2, 3], 0.5), [1.0, 1.5, 2.25])

    def test_alpha_quarter_hand_computed(self) -> None:
        # s0=4, s1=0.25*0+0.75*4=3.0
        self.assertEqual(ewma([4, 0], 0.25), [4.0, 3.0])

    def test_alpha_one_reproduces_input(self) -> None:
        values = [3.5, -2.0, 7.25, 0.0]
        self.assertEqual(ewma(values, 1), values)
        self.assertEqual(ewma(values, 1.0), values)

    def test_constant_series_is_unchanged(self) -> None:
        self.assertEqual(ewma([5, 5, 5, 5], 0.3), [5.0, 5.0, 5.0, 5.0])

    def test_output_is_float_list_of_same_length(self) -> None:
        result = ewma((1, 2, 3), 0.5)
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(v, float) for v in result))
        self.assertEqual(len(result), 3)

    def test_first_value_is_unchanged(self) -> None:
        self.assertEqual(ewma([9.5], 0.1), [9.5])
        self.assertEqual(ewma([-4], 0.9), [-4.0])

    def test_negative_values(self) -> None:
        # s0=-2, s1=0.5*2+0.5*(-2)=0.0, s2=0.5*-4+0.5*0.0=-2.0
        self.assertEqual(ewma([-2, 2, -4], 0.5), [-2.0, 0.0, -2.0])

    def test_generator_input(self) -> None:
        values = (x for x in (1, 2, 3))
        self.assertEqual(ewma(values, 0.5), [1.0, 1.5, 2.25])

    def test_deterministic_repeat(self) -> None:
        values = [0.1, 0.7, -0.3, 2.2, 1.9]
        self.assertEqual(ewma(values, 0.37), ewma(values, 0.37))

    def test_input_not_mutated(self) -> None:
        values = [1, 2, 3]
        ewma(values, 0.5)
        self.assertEqual(values, [1, 2, 3])


class TestEwmaEdgeCases(unittest.TestCase):
    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(ewma([], 0.5), [])
        self.assertEqual(ewma(iter(()), 1), [])

    def test_smallest_positive_alpha_barely_moves(self) -> None:
        result = ewma([0, 10], 1e-12)
        self.assertEqual(result[0], 0.0)
        self.assertAlmostEqual(result[1], 1e-11, places=20)

    def test_alpha_int_one_accepted(self) -> None:
        self.assertEqual(ewma([2], 1), [2.0])


class TestEwmaErrors(unittest.TestCase):
    def test_alpha_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], 0)

    def test_alpha_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], -0.1)

    def test_alpha_above_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ewma([1, 2], 1.0000001)

    def test_alpha_nan_and_infinite_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(alpha=bad), self.assertRaises(ValueError):
                ewma([1, 2], bad)

    def test_alpha_non_numeric_rejected(self) -> None:
        for bad in ("0.5", None, True, False):
            with self.subTest(alpha=bad), self.assertRaises(TypeError):
                ewma([1, 2], bad)  # type: ignore[arg-type]

    def test_alpha_rejected_even_for_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            ewma([], 0)

    def test_non_numeric_value_rejected(self) -> None:
        for bad in ("1", None, True, [1], 1 + 0j):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                ewma([1, bad], 0.5)  # type: ignore[list-item]

    def test_non_finite_value_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                ewma([1.0, bad], 0.5)

    def test_error_reports_bad_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"values\[2\]"):
            ewma([1, 2, float("nan")], 0.5)


if __name__ == "__main__":
    unittest.main()
