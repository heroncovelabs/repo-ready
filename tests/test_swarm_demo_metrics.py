import math
import unittest

from repo_ready.swarm_demo_metrics import compute_speedup


class TestComputeSpeedup(unittest.TestCase):
    def test_parallel_speedup(self) -> None:
        result = compute_speedup([2.0, 2.0, 2.0, 2.0], 2.0)
        self.assertEqual(result["sum_step_s"], 8.0)
        self.assertEqual(result["wall_s"], 2.0)
        self.assertEqual(result["speedup"], 4.0)
        self.assertEqual(result["efficiency"], 1.0)

    def test_partial_parallelism_is_rounded(self) -> None:
        result = compute_speedup([3.0, 1.0, 2.0], 4.0)
        self.assertEqual(result["sum_step_s"], 6.0)
        self.assertEqual(result["speedup"], 1.5)
        self.assertEqual(result["efficiency"], 0.5)

    def test_speedup_rounds_to_two_decimals(self) -> None:
        result = compute_speedup([1.0, 1.0, 1.0], 3.0)
        self.assertEqual(result["speedup"], 1.0)
        result = compute_speedup([1.0, 1.0, 1.0], 2.0)
        self.assertEqual(result["speedup"], 1.5)
        result = compute_speedup([10.0], 3.0)
        self.assertEqual(result["speedup"], 3.33)
        self.assertAlmostEqual(result["efficiency"], 3.33)

    def test_single_step_has_unit_speedup(self) -> None:
        result = compute_speedup([5.0], 5.0)
        self.assertEqual(result["speedup"], 1.0)
        self.assertEqual(result["efficiency"], 1.0)

    def test_integer_inputs_are_accepted(self) -> None:
        result = compute_speedup([2, 2], 2)
        self.assertEqual(result["sum_step_s"], 4.0)
        self.assertEqual(result["speedup"], 2.0)

    def test_empty_list_gives_zero_metrics(self) -> None:
        result = compute_speedup([], 3.0)
        self.assertEqual(result["sum_step_s"], 0.0)
        self.assertEqual(result["wall_s"], 3.0)
        self.assertEqual(result["speedup"], 0.0)
        self.assertEqual(result["efficiency"], 0.0)

    def test_zero_wall_time_gives_zero_speedup(self) -> None:
        result = compute_speedup([1.0, 2.0], 0.0)
        self.assertEqual(result["sum_step_s"], 3.0)
        self.assertEqual(result["wall_s"], 0.0)
        self.assertEqual(result["speedup"], 0.0)
        self.assertEqual(result["efficiency"], 0.0)

    def test_zero_durations_with_zero_wall(self) -> None:
        result = compute_speedup([0.0, 0.0], 0.0)
        self.assertEqual(result["speedup"], 0.0)
        self.assertEqual(result["efficiency"], 0.0)

    def test_negative_step_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_speedup([1.0, -0.5], 2.0)

    def test_negative_wall_time_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_speedup([1.0], -1.0)

    def test_nan_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_speedup([math.nan], 1.0)
        with self.assertRaises(ValueError):
            compute_speedup([1.0], math.nan)

    def test_infinite_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_speedup([math.inf], 1.0)
        with self.assertRaises(ValueError):
            compute_speedup([1.0], math.inf)

    def test_non_numeric_values_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_speedup(["1.0"], 1.0)
        with self.assertRaises(TypeError):
            compute_speedup([1.0], "1.0")
        with self.assertRaises(TypeError):
            compute_speedup([True], 1.0)
        with self.assertRaises(TypeError):
            compute_speedup("abc", 1.0)


if __name__ == "__main__":
    unittest.main()
