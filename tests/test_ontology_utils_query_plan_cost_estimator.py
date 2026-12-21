import unittest

from repo_ready.ontology_utils_query_plan_cost_estimator import (
    CostEstimate,
    combined_selectivity,
    estimate_read_cost,
)


class TestCombinedSelectivity(unittest.TestCase):
    def test_empty_is_one(self) -> None:
        self.assertEqual(combined_selectivity([]), 1.0)

    def test_product(self) -> None:
        self.assertAlmostEqual(combined_selectivity([0.5, 0.2]), 0.1)

    def test_out_of_range(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    combined_selectivity([bad])

    def test_non_finite_and_types(self) -> None:
        with self.assertRaises(ValueError):
            combined_selectivity([float("nan")])
        with self.assertRaises(TypeError):
            combined_selectivity(["0.5"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            combined_selectivity([True])


class TestEstimateReadCost(unittest.TestCase):
    def test_no_filters(self) -> None:
        self.assertEqual(
            estimate_read_cost([100, 50]), CostEstimate(150, 150.0, 1.0, False)
        )

    def test_filtered_rounds_up(self) -> None:
        result = estimate_read_cost([10], [0.25], cost_per_row=2.0)
        self.assertEqual(result.estimated_rows, 3)
        self.assertEqual(result.cost, 6.0)

    def test_zero_selectivity(self) -> None:
        self.assertEqual(estimate_read_cost([1000], [0.0]).estimated_rows, 0)

    def test_bounded(self) -> None:
        result = estimate_read_cost([500], max_rows=100)
        self.assertTrue(result.bounded)
        self.assertEqual(result.estimated_rows, 100)
        self.assertEqual(result.cost, 100.0)

    def test_at_bound_not_bounded(self) -> None:
        self.assertFalse(estimate_read_cost([100], max_rows=100).bounded)

    def test_empty_sources(self) -> None:
        self.assertEqual(estimate_read_cost([]).estimated_rows, 0)

    def test_deterministic(self) -> None:
        self.assertEqual(
            estimate_read_cost([7, 9], [0.3]), estimate_read_cost([7, 9], [0.3])
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            estimate_read_cost([-1])
        with self.assertRaises(TypeError):
            estimate_read_cost([1.5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            estimate_read_cost([True])
        with self.assertRaises(ValueError):
            estimate_read_cost([1], cost_per_row=-1.0)
        with self.assertRaises(ValueError):
            estimate_read_cost([1], cost_per_row=float("inf"))
        with self.assertRaises(ValueError):
            estimate_read_cost([1], max_rows=-1)
        with self.assertRaises(TypeError):
            estimate_read_cost([1], max_rows=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            estimate_read_cost([1], [2.0])


if __name__ == "__main__":
    unittest.main()
