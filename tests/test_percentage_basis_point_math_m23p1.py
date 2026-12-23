import unittest
from decimal import Decimal

from repo_ready.percentage_basis_point_math_m23p1 import (
    BPS_TOTAL,
    basis_points_to_percent,
    percent_to_basis_points,
    split_by_basis_points,
    validate_basis_points,
)


class TestValidateBasisPoints(unittest.TestCase):
    def test_accepts_bounds(self) -> None:
        self.assertEqual(validate_basis_points(0), 0)
        self.assertEqual(validate_basis_points(BPS_TOTAL), 10000)
        self.assertEqual(validate_basis_points(1234), 1234)

    def test_rejects_out_of_range(self) -> None:
        for bad in (-1, 10001):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_basis_points(bad)

    def test_rejects_non_int(self) -> None:
        for bad in (True, 1.0, "100", None, Decimal("1")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_basis_points(bad)


class TestSplitByBasisPoints(unittest.TestCase):
    def test_even_split_is_exact(self) -> None:
        shares = split_by_basis_points(Decimal("100.00"), [5000, 5000])
        self.assertEqual(shares, [Decimal("50.00"), Decimal("50.00")])

    def test_largest_remainder_gives_extra_unit_to_biggest_remainder(self) -> None:
        # 10.00 -> 1000 units; exact 333.3, 333.3, 333.4 -> floors sum 999.
        shares = split_by_basis_points(Decimal("10.00"), [3333, 3333, 3334])
        self.assertEqual(shares, [Decimal("3.33"), Decimal("3.33"), Decimal("3.34")])

    def test_largest_remainder_beats_earlier_share(self) -> None:
        # 1 unit: remainders 0.3333, 0.3333, 0.3334 -> the last share has the largest.
        shares = split_by_basis_points(Decimal("0.01"), [3333, 3333, 3334])
        self.assertEqual(shares, [Decimal("0.00"), Decimal("0.00"), Decimal("0.01")])

    def test_two_units_over_mixed_remainders(self) -> None:
        # 2 units: remainders 0.6666, 0.6666, 0.6668 -> last share, then first of the tied pair.
        shares = split_by_basis_points(Decimal("0.02"), [3333, 3333, 3334])
        self.assertEqual(shares, [Decimal("0.01"), Decimal("0.00"), Decimal("0.01")])

    def test_exact_tie_goes_to_earlier_share(self) -> None:
        # 1 unit across four equal shares: all remainders 0.25, first share wins.
        shares = split_by_basis_points(Decimal("0.01"), [2500, 2500, 2500, 2500])
        self.assertEqual(shares, [Decimal("0.01"), Decimal("0.00"), Decimal("0.00"), Decimal("0.00")])

    def test_shares_always_sum_exactly(self) -> None:
        amounts = [Decimal("0.01"), Decimal("1.99"), Decimal("12345.67"), Decimal("0")]
        splits = [
            [3333, 3333, 3334],
            [1, 9999],
            [2500, 2500, 2500, 2500],
            [1, 1, 1, 9997],
        ]
        for amount in amounts:
            for split in splits:
                with self.subTest(amount=amount, split=split):
                    shares = split_by_basis_points(amount, split)
                    self.assertEqual(sum(shares), amount)
                    self.assertEqual(len(shares), len(split))

    def test_zero_share_gets_zero(self) -> None:
        shares = split_by_basis_points(Decimal("42.00"), [0, 10000, 0])
        self.assertEqual(shares, [Decimal("0.00"), Decimal("42.00"), Decimal("0.00")])

    def test_zero_amount(self) -> None:
        shares = split_by_basis_points(Decimal("0"), [7000, 3000])
        self.assertEqual(shares, [Decimal("0.00"), Decimal("0.00")])

    def test_single_full_share(self) -> None:
        self.assertEqual(split_by_basis_points("9.99", [10000]), [Decimal("9.99")])

    def test_int_and_str_amounts(self) -> None:
        self.assertEqual(split_by_basis_points(10, [2500, 7500]), [Decimal("2.50"), Decimal("7.50")])
        self.assertEqual(split_by_basis_points(" 1.00 ", [5000, 5000]), [Decimal("0.50"), Decimal("0.50")])

    def test_custom_quantum(self) -> None:
        shares = split_by_basis_points(Decimal("10"), [3333, 3333, 3334], quantum=Decimal("1"))
        self.assertEqual(shares, [Decimal("3"), Decimal("3"), Decimal("4")])

    def test_custom_quantum_as_string(self) -> None:
        shares = split_by_basis_points(Decimal("1.000"), [5000, 5000], quantum="0.001")
        self.assertEqual(shares, [Decimal("0.500"), Decimal("0.500")])

    def test_is_deterministic(self) -> None:
        first = split_by_basis_points(Decimal("100.03"), [3333, 3333, 3334])
        second = split_by_basis_points(Decimal("100.03"), [3333, 3333, 3334])
        self.assertEqual(first, second)

    def test_rejects_negative_amount(self) -> None:
        with self.assertRaises(ValueError):
            split_by_basis_points(Decimal("-1.00"), [10000])

    def test_rejects_non_finite_amount(self) -> None:
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                split_by_basis_points(bad, [10000])

    def test_rejects_unparseable_amount(self) -> None:
        with self.assertRaises(ValueError):
            split_by_basis_points("abc", [10000])

    def test_rejects_wrong_amount_type(self) -> None:
        for bad in (1.5, None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                split_by_basis_points(bad, [10000])  # type: ignore[arg-type]

    def test_rejects_amount_not_on_quantum(self) -> None:
        with self.assertRaises(ValueError):
            split_by_basis_points(Decimal("1.001"), [10000])

    def test_rejects_non_positive_quantum(self) -> None:
        for bad in (Decimal("0"), Decimal("-0.01")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                split_by_basis_points(Decimal("1"), [10000], quantum=bad)

    def test_rejects_empty_shares(self) -> None:
        with self.assertRaises(ValueError):
            split_by_basis_points(Decimal("1"), [])

    def test_rejects_shares_not_summing_to_total(self) -> None:
        for bad in ([5000, 4999], [5000, 5001], [10000, 1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                split_by_basis_points(Decimal("1"), bad)

    def test_rejects_invalid_share_values(self) -> None:
        with self.assertRaises(ValueError):
            split_by_basis_points(Decimal("1"), [-1, 10001])
        with self.assertRaises(TypeError):
            split_by_basis_points(Decimal("1"), [5000.0, 5000])  # type: ignore[list-item]

    def test_rejects_string_shares(self) -> None:
        with self.assertRaises(TypeError):
            split_by_basis_points(Decimal("1"), "10000")  # type: ignore[arg-type]


class TestPercentToBasisPoints(unittest.TestCase):
    def test_exact_conversions(self) -> None:
        self.assertEqual(percent_to_basis_points("12.34"), 1234)
        self.assertEqual(percent_to_basis_points(Decimal("0.01")), 1)
        self.assertEqual(percent_to_basis_points(100), 10000)
        self.assertEqual(percent_to_basis_points("0"), 0)

    def test_rejects_fractional_basis_point(self) -> None:
        with self.assertRaises(ValueError):
            percent_to_basis_points("12.345")

    def test_rejects_out_of_range(self) -> None:
        for bad in ("-0.01", "100.01"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                percent_to_basis_points(bad)

    def test_rejects_invalid_text_and_type(self) -> None:
        with self.assertRaises(ValueError):
            percent_to_basis_points("half")
        with self.assertRaises(TypeError):
            percent_to_basis_points(True)  # type: ignore[arg-type]


class TestBasisPointsToPercent(unittest.TestCase):
    def test_exact_conversions(self) -> None:
        self.assertEqual(basis_points_to_percent(1234), Decimal("12.34"))
        self.assertEqual(basis_points_to_percent(1), Decimal("0.01"))
        self.assertEqual(basis_points_to_percent(10000), Decimal("100.00"))
        self.assertEqual(basis_points_to_percent(0), Decimal("0.00"))

    def test_round_trip(self) -> None:
        for bps in (0, 1, 250, 9999, 10000):
            with self.subTest(bps=bps):
                self.assertEqual(percent_to_basis_points(basis_points_to_percent(bps)), bps)

    def test_rejects_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            basis_points_to_percent(10001)
        with self.assertRaises(ValueError):
            basis_points_to_percent(-5)


if __name__ == "__main__":
    unittest.main()
