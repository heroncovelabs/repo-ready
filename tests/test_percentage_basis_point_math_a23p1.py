import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from repo_ready.percentage_basis_point_math_a23p1 import (
    BASIS_POINTS_PER_WHOLE,
    allocate_basis_points,
)


def _strings(values: tuple[Decimal, ...]) -> list[str]:
    return [str(value) for value in values]


class TestAllocateBasisPoints(unittest.TestCase):
    def test_exact_split(self) -> None:
        result = allocate_basis_points("100.00", [5000, 3000, 2000])
        self.assertEqual(_strings(result), ["50.00", "30.00", "20.00"])

    def test_leftover_goes_to_largest_remainder(self) -> None:
        # Exact entitlements in cents: 0.9999, 3.3333, 5.6668.
        result = allocate_basis_points("0.10", [999, 3333, 5668])
        self.assertEqual(_strings(result), ["0.01", "0.03", "0.06"])

    def test_ties_favor_earlier_entries(self) -> None:
        result = allocate_basis_points("0.02", [2500, 2500, 2500, 2500])
        self.assertEqual(_strings(result), ["0.01", "0.01", "0.00", "0.00"])

    def test_zero_share_receives_nothing(self) -> None:
        result = allocate_basis_points("0.01", [0, 5000, 5000])
        self.assertEqual(_strings(result), ["0.00", "0.01", "0.00"])

    def test_zero_total(self) -> None:
        result = allocate_basis_points(0, (3333, 6667))
        self.assertEqual(_strings(result), ["0.00", "0.00"])

    def test_custom_quantum(self) -> None:
        cases = [
            ("100", "1", ["34", "33", "33"]),
            ("1.00", "0.05", ["0.35", "0.35", "0.30"]),
            ("1.000", "0.001", ["0.334", "0.333", "0.333"]),
        ]
        for total, quantum, expected in cases:
            with self.subTest(total=total, quantum=quantum):
                result = allocate_basis_points(total, [3334, 3333, 3333], quantum)
                self.assertEqual(_strings(result), expected)

    def test_shares_sum_exactly_and_stay_within_one_quantum(self) -> None:
        shares = [1, 1428, 1428, 1429, 5714]
        for cents in range(0, 500):
            total = Decimal(cents).scaleb(-2)
            result = allocate_basis_points(total, shares)
            self.assertEqual(sum(result), total)
            for amount, share in zip(result, shares):
                exact = Fraction(cents * share, BASIS_POINTS_PER_WHOLE)
                self.assertLess(abs(Fraction(amount) * 100 - exact), 1)

    def test_independent_of_decimal_context(self) -> None:
        total = "1234567890123456789012345678901234567890.01"
        with localcontext() as context:
            context.prec = 3
            result = allocate_basis_points(total, [5000, 5000])
        self.assertEqual(
            _strings(result),
            [
                "617283945061728394506172839450617283945.01",
                "617283945061728394506172839450617283945.00",
            ],
        )

    def test_rejects_invalid_types(self) -> None:
        cases = [
            (1.5, [10000], "0.01"),
            (True, [10000], "0.01"),
            ("1.00", [10000], 0.01),
            ("1.00", [5000.0, 5000], "0.01"),
            ("1.00", [True, 9999], "0.01"),
            ("1.00", "10000", "0.01"),
            ("1.00", {10000}, "0.01"),
        ]
        for total, shares, quantum in cases:
            with self.subTest(total=total, shares=shares, quantum=quantum):
                with self.assertRaises(TypeError):
                    allocate_basis_points(total, shares, quantum)

    def test_rejects_invalid_values(self) -> None:
        cases = [
            ("abc", [10000], "0.01"),
            ("NaN", [10000], "0.01"),
            ("Infinity", [10000], "0.01"),
            ("-1.00", [10000], "0.01"),
            ("1E+999999999", [10000], "0.01"),
            ("0.005", [10000], "0.01"),
            ("1.00", [10000], "0"),
            ("1.00", [10000], "-0.01"),
            ("1.00", [], "0.01"),
            ("1.00", [9999], "0.01"),
            ("1.00", [10001], "0.01"),
            ("1.00", [10001, -1], "0.01"),
        ]
        for total, shares, quantum in cases:
            with self.subTest(total=total, shares=shares, quantum=quantum):
                with self.assertRaises(ValueError):
                    allocate_basis_points(total, shares, quantum)


if __name__ == "__main__":
    unittest.main()
