import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from repo_ready.percentage_basis_point_math_a23p2 import (
    TOTAL_BASIS_POINTS,
    allocate_basis_points,
)


def strings(amounts: tuple[Decimal, ...]) -> list[str]:
    return [str(amount) for amount in amounts]


class TestAllocateBasisPoints(unittest.TestCase):
    def test_total_basis_points(self) -> None:
        self.assertEqual(TOTAL_BASIS_POINTS, 10000)

    def test_even_split(self) -> None:
        self.assertEqual(
            strings(allocate_basis_points("100", [5000, 2500, 2500])),
            ["50.00", "25.00", "25.00"],
        )

    def test_largest_remainder_wins_over_position(self) -> None:
        # Quotas in cents are 1.4, 1.7 and 6.9.
        self.assertEqual(
            strings(allocate_basis_points("0.10", [1400, 1700, 6900])),
            ["0.01", "0.02", "0.07"],
        )

    def test_ties_go_to_earliest_share(self) -> None:
        self.assertEqual(
            strings(allocate_basis_points("0.02", [2500, 2500, 2500, 2500])),
            ["0.01", "0.01", "0.00", "0.00"],
        )
        self.assertEqual(
            strings(allocate_basis_points("100.00", [3333, 3333, 3334])),
            ["33.33", "33.33", "33.34"],
        )

    def test_zero_share_receives_nothing(self) -> None:
        self.assertEqual(
            strings(allocate_basis_points("0.01", [0, 5000, 0, 5000])),
            ["0.00", "0.01", "0.00", "0.00"],
        )

    def test_negative_total_mirrors_positive(self) -> None:
        shares = [3333, 3333, 3334]
        positive = allocate_basis_points("100.01", shares)
        negative = allocate_basis_points("-100.01", shares)
        self.assertEqual(negative, tuple(-amount for amount in positive))
        self.assertEqual(sum(negative), Decimal("-100.01"))

    def test_zero_total_has_no_negative_zero(self) -> None:
        self.assertEqual(
            strings(allocate_basis_points("-0.00", [5000, 5000])), ["0.00", "0.00"]
        )

    def test_fractional_basis_points(self) -> None:
        shares = [Decimal("3333.25"), "3333.25", Decimal("3333.50")]
        self.assertEqual(
            strings(allocate_basis_points("10.00", shares)), ["3.33", "3.33", "3.34"]
        )

    def test_custom_quantum(self) -> None:
        self.assertEqual(
            strings(allocate_basis_points(100, [3333, 3333, 3334], quantum=1)),
            ["33", "33", "34"],
        )
        self.assertEqual(
            strings(allocate_basis_points("1.00", [3333, 3333, 3334], quantum="0.05")),
            ["0.35", "0.30", "0.35"],
        )

    def test_accepts_generator_of_shares(self) -> None:
        self.assertEqual(
            strings(allocate_basis_points("1", (s for s in (5000, 5000)))),
            ["0.50", "0.50"],
        )

    def test_sum_and_error_bound_over_many_totals(self) -> None:
        shares = [1, 999, 1234, 3766, 4000]
        for cents in range(-250, 251):
            total = Decimal(cents).scaleb(-2)
            amounts = allocate_basis_points(total, shares)
            self.assertEqual(sum(amounts), total)
            for amount, share in zip(amounts, shares):
                exact = Fraction(total) * share / TOTAL_BASIS_POINTS
                self.assertLess(abs(Fraction(amount) - exact), Fraction(1, 100))

    def test_independent_of_decimal_context(self) -> None:
        total = "1234567890123456789012345678901234567890.01"
        shares = [3333, 3333, 3334]
        expected = allocate_basis_points(total, shares)
        with localcontext() as context:
            context.prec = 3
            actual = allocate_basis_points(total, shares)
        self.assertEqual(strings(actual), strings(expected))
        self.assertEqual(sum(map(Fraction, actual)), Fraction(total))

    def test_rejects_unsupported_types(self) -> None:
        cases = (
            (1.0, [10000], "0.01"),
            (True, [10000], "0.01"),
            ("1", [10000.0], "0.01"),
            ("1", [True, 9999], "0.01"),
            ("1", [10000], 0.01),
        )
        for total, shares, quantum in cases:
            with self.subTest(total=total, shares=shares, quantum=quantum):
                with self.assertRaises(TypeError):
                    allocate_basis_points(total, shares, quantum=quantum)

    def test_rejects_invalid_values(self) -> None:
        cases = (
            ("abc", [10000], "0.01"),
            ("NaN", [10000], "0.01"),
            ("Infinity", [10000], "0.01"),
            ("0.005", [10000], "0.01"),
            ("1", [], "0.01"),
            ("1", [9999], "0.01"),
            ("1", [5000, 5001], "0.01"),
            ("1", [-1, 10001], "0.01"),
            ("1", ["NaN"], "0.01"),
            ("1", [10000], "0"),
            ("1", [10000], "-0.01"),
        )
        for total, shares, quantum in cases:
            with self.subTest(total=total, shares=shares, quantum=quantum):
                with self.assertRaises(ValueError):
                    allocate_basis_points(total, shares, quantum=quantum)


if __name__ == "__main__":
    unittest.main()
