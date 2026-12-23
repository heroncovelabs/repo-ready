import unittest
from decimal import Decimal, localcontext

from repo_ready.percentage_basis_point_math_s23p1 import (
    BASIS_POINTS_PER_WHOLE,
    DEFAULT_QUANTUM,
    allocate_by_basis_points,
    apply_basis_points,
    percent_to_basis_points,
)

D = Decimal


class TestPercentToBasisPoints(unittest.TestCase):
    def test_converts_exact_percentages(self) -> None:
        self.assertEqual(percent_to_basis_points(D("12.34")), 1234)
        self.assertEqual(percent_to_basis_points(D("0.01")), 1)
        self.assertEqual(percent_to_basis_points(D("50")), 5000)
        self.assertEqual(percent_to_basis_points(100), BASIS_POINTS_PER_WHOLE)
        self.assertEqual(percent_to_basis_points(0), 0)

    def test_accepts_trailing_zeros_and_exponents(self) -> None:
        self.assertEqual(percent_to_basis_points(D("12.3400")), 1234)
        self.assertEqual(percent_to_basis_points(D("1E+1")), 1000)

    def test_rejects_fractional_basis_points(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole number of basis points"):
            percent_to_basis_points(D("12.345"))

    def test_rejects_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            percent_to_basis_points(D("100.01"))
        with self.assertRaises(ValueError):
            percent_to_basis_points(D("-0.01"))

    def test_rejects_non_finite(self) -> None:
        for bad in (D("NaN"), D("Infinity"), D("-Infinity")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                percent_to_basis_points(bad)

    def test_rejects_wrong_types(self) -> None:
        for bad in (12.5, True, "12", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                percent_to_basis_points(bad)  # type: ignore[arg-type]


class TestApplyBasisPoints(unittest.TestCase):
    def test_exact_share(self) -> None:
        self.assertEqual(apply_basis_points(D("100.00"), 1234), D("12.34"))
        self.assertEqual(apply_basis_points(D("1"), 1), D("0.0001"))
        self.assertEqual(apply_basis_points(D("0.03"), 3333), D("0.009999"))
        self.assertEqual(apply_basis_points(7, BASIS_POINTS_PER_WHOLE), D("7"))
        self.assertEqual(apply_basis_points(D("-50"), 2500), D("-12.5"))
        self.assertEqual(apply_basis_points(D("123.45"), 0), D("0"))

    def test_exact_beyond_default_precision(self) -> None:
        amount = D("1234567890123456789012345678.99")
        self.assertEqual(
            apply_basis_points(amount, 1),
            D("123456789012345678901234.567899"),
        )

    def test_exact_for_long_fractional_amount(self) -> None:
        # 2 ** -100 has a 70-digit coefficient and 100 fractional digits.
        amount = D(f"{5 ** 100}E-100")
        self.assertEqual(apply_basis_points(amount, 1), D(f"{5 ** 100}E-104"))

    def test_independent_of_ambient_context(self) -> None:
        with localcontext() as ctx:
            ctx.prec = 3
            self.assertEqual(apply_basis_points(D("98765.43"), 1234), D("12187.654062"))

    def test_rejects_invalid_basis_points(self) -> None:
        with self.assertRaises(ValueError):
            apply_basis_points(D("1"), -1)
        with self.assertRaises(ValueError):
            apply_basis_points(D("1"), BASIS_POINTS_PER_WHOLE + 1)
        for bad in (1.5, True, D("1"), "1"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                apply_basis_points(D("1"), bad)  # type: ignore[arg-type]

    def test_rejects_invalid_amount(self) -> None:
        with self.assertRaises(TypeError):
            apply_basis_points(1.0, 100)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            apply_basis_points(D("NaN"), 100)


class TestAllocateByBasisPoints(unittest.TestCase):
    def test_even_split_needs_no_rounding(self) -> None:
        self.assertEqual(
            allocate_by_basis_points(D("100.00"), [5000, 5000]),
            [D("50.00"), D("50.00")],
        )

    def test_largest_remainder_thirds(self) -> None:
        shares = allocate_by_basis_points(D("100.00"), [3334, 3333, 3333])
        self.assertEqual(shares, [D("33.34"), D("33.33"), D("33.33")])
        self.assertEqual(sum(shares), D("100.00"))

    def test_leftover_goes_to_largest_remainder(self) -> None:
        # Exact shares: 0.0333, 0.0666, 0.0001 -> floors 0.03, 0.06, 0.00
        # with remainders 33, 66, 1 hundredths of a cent; one cent left over.
        shares = allocate_by_basis_points(D("0.10"), [3330, 6660, 10])
        self.assertEqual(shares, [D("0.03"), D("0.07"), D("0.00")])

    def test_ties_broken_by_lower_index(self) -> None:
        self.assertEqual(
            allocate_by_basis_points(D("0.01"), [2500, 2500, 2500, 2500]),
            [D("0.01"), D("0.00"), D("0.00"), D("0.00")],
        )
        self.assertEqual(
            allocate_by_basis_points(D("0.02"), [2500, 2500, 2500, 2500]),
            [D("0.01"), D("0.01"), D("0.00"), D("0.00")],
        )
        self.assertEqual(
            allocate_by_basis_points(D("0.05"), [3000, 3000, 4000]),
            [D("0.02"), D("0.01"), D("0.02")],
        )

    def test_shares_always_sum_exactly(self) -> None:
        weight_sets = [
            [1, 9999],
            [3333, 3333, 3334],
            [1234, 2345, 3456, 2965],
            [1] * 10 + [9990],
            [10_000],
            [0, 10_000, 0],
        ]
        amounts = [D("0.00"), D("0.01"), D("0.07"), D("1.00"), D("99.99"), D("123456.78")]
        for weights in weight_sets:
            for amount in amounts:
                with self.subTest(weights=weights, amount=amount):
                    shares = allocate_by_basis_points(amount, weights)
                    self.assertEqual(len(shares), len(weights))
                    self.assertEqual(sum(shares, D("0")), amount)
                    for share, weight in zip(shares, weights):
                        exact = apply_basis_points(amount, weight)
                        self.assertLess(abs(share - exact), DEFAULT_QUANTUM)
                        self.assertEqual(share.as_tuple().exponent, -2)

    def test_zero_weight_gets_zero(self) -> None:
        self.assertEqual(
            allocate_by_basis_points(D("10.01"), [0, 5000, 5000, 0]),
            [D("0.00"), D("5.01"), D("5.00"), D("0.00")],
        )

    def test_single_recipient_gets_everything(self) -> None:
        self.assertEqual(allocate_by_basis_points(D("42.42"), [10_000]), [D("42.42")])

    def test_zero_amount(self) -> None:
        self.assertEqual(
            allocate_by_basis_points(D("0"), [3000, 7000]), [D("0.00"), D("0.00")]
        )

    def test_negative_amount_mirrors_positive(self) -> None:
        weights = [3334, 3333, 3333]
        positive = allocate_by_basis_points(D("1.00"), weights)
        negative = allocate_by_basis_points(D("-1.00"), weights)
        self.assertEqual(negative, [-share for share in positive])
        self.assertEqual(sum(negative), D("-1.00"))

    def test_int_amount_and_custom_quantum(self) -> None:
        self.assertEqual(
            allocate_by_basis_points(10, [3333, 3333, 3334], quantum=D("1")),
            [D("3"), D("3"), D("4")],
        )
        self.assertEqual(
            allocate_by_basis_points(D("1.00"), [5000, 5000], quantum=D("0.05")),
            [D("0.50"), D("0.50")],
        )
        self.assertEqual(
            allocate_by_basis_points(D("0.15"), [5000, 5000], quantum=D("0.05")),
            [D("0.10"), D("0.05")],
        )
        self.assertEqual(
            allocate_by_basis_points(D("1"), [3333, 3333, 3334], quantum=D("0.001")),
            [D("0.333"), D("0.333"), D("0.334")],
        )

    def test_accepts_tuple_weights(self) -> None:
        self.assertEqual(
            allocate_by_basis_points(D("1.00"), (2500, 7500)), [D("0.25"), D("0.75")]
        )

    def test_large_amount_beyond_default_precision(self) -> None:
        amount = D("1234567890123456789012345678.91")
        shares = allocate_by_basis_points(amount, [3333, 3333, 3334])
        with localcontext() as ctx:
            ctx.prec = 50
            self.assertEqual(sum(shares, D("0")), amount)
        self.assertEqual(
            shares,
            [
                D("411481477778148147777814814.78"),
                D("411481477778148147777814814.78"),
                D("411604934567160493456716049.35"),
            ],
        )

    def test_independent_of_ambient_context(self) -> None:
        expected = allocate_by_basis_points(D("98765.43"), [1234, 4321, 4445])
        with localcontext() as ctx:
            ctx.prec = 3
            self.assertEqual(
                allocate_by_basis_points(D("98765.43"), [1234, 4321, 4445]), expected
            )

    def test_deterministic(self) -> None:
        args = (D("1000.01"), [1111, 2222, 3333, 3334])
        self.assertEqual(allocate_by_basis_points(*args), allocate_by_basis_points(*args))

    def test_does_not_mutate_weights(self) -> None:
        weights = [3334, 3333, 3333]
        allocate_by_basis_points(D("1.00"), weights)
        self.assertEqual(weights, [3334, 3333, 3333])

    def test_rejects_weights_not_summing_to_whole(self) -> None:
        for weights in ([5000, 4999], [5000, 5001], [0]):
            with self.subTest(weights=weights), self.assertRaisesRegex(
                ValueError, "must sum to 10000"
            ):
                allocate_by_basis_points(D("1.00"), weights)

    def test_rejects_empty_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            allocate_by_basis_points(D("1.00"), [])

    def test_rejects_out_of_range_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, r"basis_points\[1\]"):
            allocate_by_basis_points(D("1.00"), [5000, -1])
        with self.assertRaisesRegex(ValueError, r"basis_points\[0\]"):
            allocate_by_basis_points(D("1.00"), [10_001])

    def test_rejects_non_int_weight(self) -> None:
        for bad in (5000.0, True, D("5000"), "5000"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                allocate_by_basis_points(D("1.00"), [bad, 5000])  # type: ignore[list-item]

    def test_rejects_non_sequence_weights(self) -> None:
        for bad in ("10000", {10_000}, 10_000, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                allocate_by_basis_points(D("1.00"), bad)  # type: ignore[arg-type]

    def test_rejects_amount_not_multiple_of_quantum(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a multiple of quantum"):
            allocate_by_basis_points(D("1.005"), [5000, 5000])
        with self.assertRaisesRegex(ValueError, "not a multiple of quantum"):
            allocate_by_basis_points(D("0.12"), [5000, 5000], quantum=D("0.05"))

    def test_rejects_invalid_amount(self) -> None:
        for bad in (1.0, False, "1.00", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                allocate_by_basis_points(bad, [10_000])  # type: ignore[arg-type]
        for bad in (D("NaN"), D("Infinity"), D("-Infinity")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                allocate_by_basis_points(bad, [10_000])

    def test_rejects_invalid_quantum(self) -> None:
        for bad in (D("0"), D("-0.01")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "positive"):
                allocate_by_basis_points(D("1.00"), [10_000], quantum=bad)
        with self.assertRaises(ValueError):
            allocate_by_basis_points(D("1.00"), [10_000], quantum=D("NaN"))
        for bad in (0.01, 1, True, "0.01"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                allocate_by_basis_points(D("1.00"), [10_000], quantum=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
