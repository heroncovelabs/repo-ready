import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.bt_subnet_gamma_allocation_simulator import (
    GammaScenario,
    render_allocation_markdown,
    simulate_allocations,
)


def scenario(**overrides: object) -> GammaScenario:
    values = {
        "monthly_emission": "100",
        "public_repo_tasks": 6,
        "private_repo_tasks": 2,
        "public_repo_task_allocation": "10",
        "private_repo_task_allocation": "20",
        "months": 1,
    }
    values.update(overrides)
    return GammaScenario(**values)


class TestSimulation(unittest.TestCase):
    def test_fully_funded_month(self) -> None:
        row = simulate_allocations(scenario(monthly_emission="120")).months[0]
        self.assertEqual((row.public_repo_funded, row.private_repo_funded), (6, 2))
        self.assertEqual(row.public_repo_allocated, Decimal("60"))
        self.assertEqual(row.private_repo_allocated, Decimal("40"))
        self.assertEqual(row.unallocated, Decimal("20"))
        self.assertEqual(row.shortfall, Decimal("0"))
        self.assertEqual(row.coverage, Decimal("1.0000"))

    def test_shortage_is_split_pro_rata(self) -> None:
        result = simulate_allocations(scenario(monthly_emission="50"))
        row = result.months[0]
        self.assertEqual((row.public_repo_funded, row.private_repo_funded), (3, 1))
        self.assertEqual(row.unallocated, Decimal("0"))
        self.assertEqual(row.shortfall, Decimal("50"))
        self.assertEqual(row.coverage, Decimal("0.5000"))
        self.assertEqual(result.first_shortfall_month, 1)

    def test_remainder_goes_to_largest_fraction(self) -> None:
        row = simulate_allocations(scenario(
            monthly_emission="10", public_repo_tasks=1, private_repo_tasks=2,
            private_repo_task_allocation="10",
        )).months[0]
        self.assertEqual((row.public_repo_funded, row.private_repo_funded), (0, 1))

    def test_public_repo_wins_tie(self) -> None:
        row = simulate_allocations(scenario(
            monthly_emission="10", public_repo_tasks=1, private_repo_tasks=1,
            private_repo_task_allocation="10",
        )).months[0]
        self.assertEqual((row.public_repo_funded, row.private_repo_funded), (1, 0))

    def test_remainder_funds_cheaper_tasks(self) -> None:
        row = simulate_allocations(scenario(
            monthly_emission="99", public_repo_tasks=10, private_repo_tasks=1,
            public_repo_task_allocation="1", private_repo_task_allocation="1000",
        )).months[0]
        self.assertEqual((row.public_repo_funded, row.private_repo_funded), (10, 0))
        self.assertEqual(row.unallocated, Decimal("89"))

    def test_carry_over_accumulates(self) -> None:
        result = simulate_allocations(
            scenario(monthly_emission="130", months=3, carry_over_unallocated=True)
        )
        self.assertEqual([row.carried_in for row in result.months], [0, 30, 60])
        self.assertEqual(result.final_unallocated, Decimal("90"))
        self.assertEqual(result.total_emission, result.total_allocated + 90)

    def test_unallocated_lapses_without_carry_over(self) -> None:
        result = simulate_allocations(scenario(monthly_emission="130", months=3))
        self.assertEqual([row.carried_in for row in result.months], [0, 0, 0])
        self.assertEqual(result.final_unallocated, Decimal("30"))
        self.assertIsNone(result.first_shortfall_month)

    def test_emission_and_volume_rates_compound(self) -> None:
        result = simulate_allocations(scenario(
            months=3, emission_change_rate="-0.5", volume_growth_rate="0.5",
        ))
        self.assertEqual([row.emission for row in result.months], [100, 50, 25])
        self.assertEqual([row.public_repo_requested for row in result.months], [6, 9, 13])
        self.assertEqual([row.private_repo_requested for row in result.months], [2, 3, 4])
        self.assertEqual(result.total_requested_tasks, 37)
        self.assertEqual(result.first_shortfall_month, 2)

    def test_emission_rounds_down_to_smallest_unit(self) -> None:
        result = simulate_allocations(scenario(
            monthly_emission="0.000000003", months=2, emission_change_rate="-0.5",
        ))
        self.assertEqual(result.months[1].emission, Decimal("0.000000001"))

    def test_no_demand(self) -> None:
        result = simulate_allocations(scenario(public_repo_tasks=0, private_repo_tasks=0))
        self.assertIsNone(result.coverage)
        self.assertIsNone(result.months[0].coverage)
        self.assertEqual(result.final_unallocated, Decimal("100"))

    def test_zero_emission(self) -> None:
        result = simulate_allocations(scenario(monthly_emission="-0"))
        self.assertEqual(result.total_funded_tasks, 0)
        self.assertEqual(result.coverage, Decimal("0"))
        self.assertEqual(result.to_dict()["total_emission"], "0.000000000")

    def test_coverage_never_rounds_up_to_full(self) -> None:
        result = simulate_allocations(scenario(
            monthly_emission="99999", public_repo_tasks=100000, private_repo_tasks=0,
            public_repo_task_allocation="1",
        ))
        self.assertEqual(result.coverage, Decimal("0.9999"))

    def test_extreme_bounds_stay_exact(self) -> None:
        result = simulate_allocations(scenario(
            monthly_emission=10**18, public_repo_tasks=10**9, private_repo_tasks=10**9,
            public_repo_task_allocation="0.000000001",
            private_repo_task_allocation=10**18,
            months=120, emission_change_rate=1, volume_growth_rate=1,
            carry_over_unallocated=True,
        ))
        with localcontext() as context:
            context.prec = 100
            self.assertEqual(
                result.total_emission,
                result.total_allocated + result.final_unallocated,
            )

    def test_result_ignores_ambient_decimal_context(self) -> None:
        inputs = {"monthly_emission": "123456.789", "months": 4}
        expected = simulate_allocations(scenario(**inputs))
        with localcontext() as context:
            context.prec = 3
            self.assertEqual(simulate_allocations(scenario(**inputs)), expected)


class TestValidation(unittest.TestCase):
    def test_wrong_types(self) -> None:
        cases = [
            ("monthly_emission", 1.5),
            ("monthly_emission", True),
            ("monthly_emission", None),
            ("public_repo_tasks", "6"),
            ("private_repo_tasks", True),
            ("months", 1.0),
            ("carry_over_unallocated", 1),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(TypeError, name):
                    scenario(**{name: value})

    def test_invalid_values(self) -> None:
        cases = [
            ("monthly_emission", "-1"),
            ("monthly_emission", "abc"),
            ("monthly_emission", "NaN"),
            ("monthly_emission", "Infinity"),
            ("monthly_emission", "1e19"),
            ("monthly_emission", "0.0000000001"),
            ("public_repo_task_allocation", "0"),
            ("private_repo_task_allocation", "-5"),
            ("public_repo_tasks", -1),
            ("private_repo_tasks", 10**9 + 1),
            ("months", 0),
            ("months", 121),
            ("emission_change_rate", "-1.1"),
            ("volume_growth_rate", "1.1"),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    scenario(**{name: value})


class TestOutput(unittest.TestCase):
    def test_to_dict_is_json_friendly(self) -> None:
        data = simulate_allocations(scenario(monthly_emission="50")).to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(data["total_shortfall"], "50.000000000")
        self.assertEqual(data["months"][0]["coverage"], "0.5000")

    def test_markdown_report(self) -> None:
        text = render_allocation_markdown(simulate_allocations(scenario(monthly_emission="50")))
        self.assertIn(
            "| 1 | 50.000000000 | 0.000000000 | 3/6 | 1/2 | 0.000000000 "
            "| 50.000000000 | 0.5000 |",
            text,
        )
        self.assertIn("- Graded tasks funded: 4/8", text)
        self.assertIn("- First shortfall month: 1", text)
        self.assertTrue(text.endswith("Prepared by The Ormas team.\n"))

    def test_markdown_without_demand(self) -> None:
        text = render_allocation_markdown(simulate_allocations(
            scenario(public_repo_tasks=0, private_repo_tasks=0)
        ))
        self.assertIn("| n/a |", text)
        self.assertIn("- First shortfall month: none", text)


if __name__ == "__main__":
    unittest.main()
