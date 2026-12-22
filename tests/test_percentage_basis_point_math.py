import unittest
from decimal import Decimal, localcontext

from repo_ready.percentage_basis_point_math import (
    DEFAULT_QUANTUM,
    TOTAL_BASIS_POINTS,
    allocate_by_basis_points,
)


class TestHappyPath(unittest.TestCase):
    def test_total_constant(self) -> None:
        self.assertEqual(TOTAL_BASIS_POINTS, 10_000)

    def test_even_split(self) -> None:
        result = allocate_by_basis_points(Decimal("100.00"), [5000, 5000])
        self.assertEqual(result, [Decimal("50.00"), Decimal("50.00")])

    def test_exact_split_without_remainder(self) -> None:
        result = allocate_by_basis_points(Decimal("10.00"), [2500, 2500, 5000])
        self.assertEqual(result, [Decimal("2.50"), Decimal("2.50"), Decimal("5.00")])

    def test_largest_remainder_gets_extra_unit(self) -> None:
        # 10.00 in cents = 1000 units; shares 3333/3333/3334 -> 333.3/333.3/333.4
        # floors 333, 333, 333 leave 1 unit, which goes to the largest remainder.
        result = allocate_by_basis_points(Decimal("10.00"), [3333, 3333, 3334])
        self.assertEqual(result, [Decimal("3.33"), Decimal("3.33"), Decimal("3.34")])
        self.assertEqual(sum(result), Decimal("10.00"))

    def test_tie_goes_to_lower_index(self) -> None:
        # 1 unit across three equal thirds: remainders tie, index 0 wins.
        result = allocate_by_basis_points(Decimal("0.01"), [3334, 3333, 3333])
        self.assertEqual(result, [Decimal("0.01"), Decimal("0.00"), Decimal("0.00")])

    def test_tie_is_deterministic_across_calls(self) -> None:
        first = allocate_by_basis_points(Decimal("0.02"), [3333, 3333, 3334])
        second = allocate_by_basis_points(Decimal("0.02"), [3333, 3333, 3334])
        self.assertEqual(first, second)

    def test_sum_always_equals_amount(self) -> None:
        shares = [1234, 2345, 3456, 2965]
        self.assertEqual(sum(shares), TOTAL_BASIS_POINTS)
        for amount in (Decimal("0.01"), Decimal("1.23"), Decimal("99999.99")):
            result = allocate_by_basis_points(amount, shares)
            self.assertEqual(sum(result), amount)

    def test_zero_share_gets_zero(self) -> None:
        result = allocate_by_basis_points(Decimal("7.77"), [0, 10_000])
        self.assertEqual(result, [Decimal("0.00"), Decimal("7.77")])

    def test_single_share_takes_everything(self) -> None:
        result = allocate_by_basis_points(Decimal("12.34"), [10_000])
        self.assertEqual(result, [Decimal("12.34")])

    def test_returns_list_of_decimals_in_input_order(self) -> None:
        result = allocate_by_basis_points(Decimal("1.00"), [7000, 3000])
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(item, Decimal) for item in result))
        self.assertEqual(result, [Decimal("0.70"), Decimal("0.30")])

    def test_int_amount_accepted(self) -> None:
        result = allocate_by_basis_points(10, [5000, 5000], quantum=Decimal("1"))
        self.assertEqual(result, [Decimal("5"), Decimal("5")])

    def test_custom_quantum_whole_units(self) -> None:
        # 10 whole units split exactly 3/3/4 with no remainder.
        result = allocate_by_basis_points(
            Decimal("10"), [3000, 3000, 4000], quantum=Decimal("1")
        )
        self.assertEqual(result, [Decimal("3"), Decimal("3"), Decimal("4")])

    def test_custom_quantum_tenths(self) -> None:
        result = allocate_by_basis_points(
            Decimal("1.0"), [3333, 3333, 3334], quantum=Decimal("0.1")
        )
        self.assertEqual(result, [Decimal("0.3"), Decimal("0.3"), Decimal("0.4")])

    def test_quantum_tens(self) -> None:
        result = allocate_by_basis_points(
            Decimal("50"), [5000, 5000], quantum=Decimal("10")
        )
        # 5 units split 2.5/2.5: tie goes to index 0.
        self.assertEqual(result, [Decimal("30"), Decimal("20")])

    def test_default_quantum_is_cent(self) -> None:
        self.assertEqual(DEFAULT_QUANTUM, Decimal("0.01"))

    def test_large_amount_exact_beyond_default_precision(self) -> None:
        amount = Decimal("1" * 40 + ".99")
        result = allocate_by_basis_points(amount, [1, 9999])
        with localcontext() as ctx:
            ctx.prec = 200
            self.assertEqual(sum(result), amount)
            # The 1 bp share is within one cent of its exact entitlement.
            exact = amount / 10_000
            self.assertLessEqual(abs(result[0] - exact), Decimal("0.01"))

    def test_zero_amount(self) -> None:
        result = allocate_by_basis_points(Decimal("0.00"), [2500, 7500])
        self.assertEqual(result, [Decimal("0.00"), Decimal("0.00")])

    def test_amount_with_positive_exponent(self) -> None:
        result = allocate_by_basis_points(Decimal("1E+3"), [2500, 7500])
        self.assertEqual(sum(result), Decimal("1000"))
        self.assertEqual(result, [Decimal("250.00"), Decimal("750.00")])

    def test_output_is_deterministic(self) -> None:
        shares = [1, 2, 3, 9994]
        runs = [allocate_by_basis_points(Decimal("0.05"), shares) for _ in range(3)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])


class TestAmountErrors(unittest.TestCase):
    def test_amount_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points("1.00", [10_000])  # type: ignore[arg-type]

    def test_amount_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(1.0, [10_000])  # type: ignore[arg-type]

    def test_amount_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(True, [10_000])  # type: ignore[arg-type]

    def test_amount_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("NaN"), [10_000])

    def test_amount_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("Infinity"), [10_000])

    def test_amount_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("-0.01"), [10_000])

    def test_amount_not_multiple_of_quantum(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1.005"), [5000, 5000])

    def test_amount_not_multiple_of_whole_quantum(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("10.5"), [5000, 5000], quantum=Decimal("1"))


class TestQuantumErrors(unittest.TestCase):
    def test_quantum_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), [10_000], quantum=0.01)  # type: ignore[arg-type]

    def test_quantum_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [10_000], quantum=Decimal("0"))

    def test_quantum_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [10_000], quantum=Decimal("-0.01"))

    def test_quantum_not_power_of_ten_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [10_000], quantum=Decimal("0.05"))

    def test_quantum_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [10_000], quantum=Decimal("NaN"))

    def test_quantum_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [10_000], quantum=Decimal("Infinity"))


class TestSharesErrors(unittest.TestCase):
    def test_shares_not_sequence(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), 10_000)  # type: ignore[arg-type]

    def test_shares_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), "10000")  # type: ignore[arg-type]

    def test_shares_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [])

    def test_shares_sum_too_small(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [5000, 4999])

    def test_shares_sum_too_large(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [5000, 5001])

    def test_shares_negative_entry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate_by_basis_points(Decimal("1"), [-1, 10_001])

    def test_shares_float_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), [5000.0, 5000])  # type: ignore[list-item]

    def test_shares_bool_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), [True, 9999])  # type: ignore[list-item]

    def test_shares_none_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), [None, 10_000])  # type: ignore[list-item]

    def test_shares_none_argument_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
