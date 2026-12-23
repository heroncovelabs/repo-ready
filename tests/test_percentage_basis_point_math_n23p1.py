import unittest
from decimal import Decimal, localcontext

from repo_ready.percentage_basis_point_math_n23p1 import (
    BASIS_POINTS_TOTAL,
    allocate_by_basis_points,
)


def _strings(values: tuple[Decimal, ...]) -> list[str]:
    return [str(value) for value in values]


class TestAllocateByBasisPoints(unittest.TestCase):
    def test_exact_split_needs_no_rounding(self) -> None:
        result = allocate_by_basis_points("100.00", [5000, 3000, 2000])
        self.assertEqual(_strings(result), ["50.00", "30.00", "20.00"])

    def test_largest_remainder_gets_leftover(self) -> None:
        # Exact cents are 1.6665, 1.6665 and 1.667.
        result = allocate_by_basis_points("0.05", [3333, 3333, 3334])
        self.assertEqual(_strings(result), ["0.02", "0.01", "0.02"])

    def test_ties_go_to_earlier_shares(self) -> None:
        result = allocate_by_basis_points("0.02", [2500, 2500, 2500, 2500])
        self.assertEqual(_strings(result), ["0.01", "0.01", "0.00", "0.00"])

    def test_zero_share_receives_nothing(self) -> None:
        result = allocate_by_basis_points("0.01", [0, 5000, 5000])
        self.assertEqual(_strings(result), ["0.00", "0.01", "0.00"])

    def test_negative_total_mirrors_positive_without_negative_zero(self) -> None:
        result = allocate_by_basis_points("-0.02", [2500, 2500, 2500, 2500])
        self.assertEqual(_strings(result), ["-0.01", "-0.01", "0.00", "0.00"])

    def test_zero_total(self) -> None:
        result = allocate_by_basis_points("-0", [1, 9999])
        self.assertEqual(_strings(result), ["0.00", "0.00"])

    def test_custom_quantum(self) -> None:
        self.assertEqual(
            _strings(allocate_by_basis_points(10, [3333, 3333, 3334], quantum=1)),
            ["3", "3", "4"],
        )
        self.assertEqual(
            _strings(allocate_by_basis_points("0.15", [5000, 5000], quantum="0.05")),
            ["0.10", "0.05"],
        )

    def test_shares_may_be_a_generator(self) -> None:
        result = allocate_by_basis_points("1.00", (share for share in (7500, 2500)))
        self.assertEqual(_strings(result), ["0.75", "0.25"])

    def test_ignores_decimal_context_precision(self) -> None:
        total = Decimal("123456789012345678901234567890.01")
        with localcontext() as context:
            context.prec = 3
            result = allocate_by_basis_points(total, [5000, 5000])
        self.assertEqual(
            _strings(result),
            ["61728394506172839450617283945.01", "61728394506172839450617283945.00"],
        )

    def test_invariants_over_many_totals(self) -> None:
        shares = (1, 1234, 3333, 0, 5432)
        for cents in range(-250, 251):
            total = Decimal(cents).scaleb(-2)
            result = allocate_by_basis_points(total, shares)
            self.assertEqual(sum(result), total)
            for amount, share in zip(result, shares):
                exact = total * share / BASIS_POINTS_TOTAL
                self.assertLess(abs(amount - exact), Decimal("0.01"))

    def test_rejects_bad_types(self) -> None:
        for args in ((1.5, [10000]), (True, [10000]), (1, [10000.0]), (1, [True, 9999])):
            with self.subTest(args=args), self.assertRaises(TypeError):
                allocate_by_basis_points(*args)
        with self.assertRaises(TypeError):
            allocate_by_basis_points(1, [10000], quantum=0.01)

    def test_rejects_bad_totals_and_quanta(self) -> None:
        for total, quantum in (
            ("abc", "0.01"),
            ("NaN", "0.01"),
            ("Infinity", "0.01"),
            ("0.005", "0.01"),
            ("1", "0"),
            ("1", "-0.01"),
            ("1", "NaN"),
        ):
            with self.subTest(total=total, quantum=quantum), self.assertRaises(ValueError):
                allocate_by_basis_points(total, [10000], quantum=quantum)

    def test_rejects_bad_shares(self) -> None:
        for shares in ([], [9999], [5000, 5001], [-1, 10001]):
            with self.subTest(shares=shares), self.assertRaises(ValueError):
                allocate_by_basis_points("1.00", shares)


if __name__ == "__main__":
    unittest.main()
