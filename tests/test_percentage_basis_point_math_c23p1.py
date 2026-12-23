import unittest
from decimal import Decimal, localcontext

from repo_ready.percentage_basis_point_math_c23p1 import (
    BASIS_POINTS_PER_WHOLE,
    allocate_by_basis_points,
    basis_points_of,
    basis_points_to_percent,
    percent_to_basis_points,
)


class TestBasisPointsToPercent(unittest.TestCase):
    def test_converts_exactly(self) -> None:
        self.assertEqual(basis_points_to_percent(125), Decimal("1.25"))
        self.assertEqual(basis_points_to_percent(BASIS_POINTS_PER_WHOLE), Decimal("100"))
        self.assertEqual(basis_points_to_percent(0), Decimal("0"))
        self.assertEqual(basis_points_to_percent(-50), Decimal("-0.5"))

    def test_rejects_non_int(self) -> None:
        for bad in (1.5, "125", Decimal("125"), True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                basis_points_to_percent(bad)  # type: ignore[arg-type]


class TestPercentToBasisPoints(unittest.TestCase):
    def test_converts_exactly(self) -> None:
        self.assertEqual(percent_to_basis_points(Decimal("1.25")), 125)
        self.assertEqual(percent_to_basis_points(100), 10_000)
        self.assertEqual(percent_to_basis_points(Decimal("0.01")), 1)
        self.assertEqual(percent_to_basis_points(Decimal("-2.5")), -250)
        self.assertEqual(percent_to_basis_points(Decimal("3.1000")), 310)

    def test_round_trip(self) -> None:
        for bps in (-10_001, -1, 0, 1, 99, 333, 10_000, 123_456):
            with self.subTest(bps=bps):
                self.assertEqual(percent_to_basis_points(basis_points_to_percent(bps)), bps)

    def test_rejects_fractional_basis_points(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole number of basis points"):
            percent_to_basis_points(Decimal("0.005"))

    def test_rejects_non_finite(self) -> None:
        for bad in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                percent_to_basis_points(bad)

    def test_rejects_wrong_types(self) -> None:
        for bad in (1.25, "1.25", False, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                percent_to_basis_points(bad)  # type: ignore[arg-type]


class TestBasisPointsOf(unittest.TestCase):
    def test_exact_results(self) -> None:
        self.assertEqual(basis_points_of(Decimal("200.00"), 250), Decimal("5.00"))
        self.assertEqual(basis_points_of(1000, 10_000), Decimal("1000.00"))
        self.assertEqual(basis_points_of(Decimal("123.45"), 0), Decimal("0.00"))
        self.assertEqual(basis_points_of(Decimal("-80"), 125), Decimal("-1.00"))

    def test_result_is_quantized_to_places(self) -> None:
        result = basis_points_of(Decimal("10"), 1, places=4)
        self.assertEqual(str(result), "0.0010")
        self.assertEqual(str(basis_points_of(Decimal("10"), 5_000, places=0)), "5")

    def test_rounds_half_even(self) -> None:
        # 0.125 -> 0.12 and 0.375 -> 0.38 under banker's rounding.
        self.assertEqual(basis_points_of(Decimal("1.25"), 1_000), Decimal("0.12"))
        self.assertEqual(basis_points_of(Decimal("3.75"), 1_000), Decimal("0.38"))
        self.assertEqual(basis_points_of(Decimal("-1.25"), 1_000), Decimal("-0.12"))

    def test_supports_more_than_whole(self) -> None:
        self.assertEqual(basis_points_of(Decimal("10"), 25_000), Decimal("25.00"))

    def test_independent_of_decimal_context(self) -> None:
        amount = Decimal("123456789012345678901234567890.12")
        expected = basis_points_of(amount, 3_333)
        with localcontext() as ctx:
            ctx.prec = 3
            self.assertEqual(basis_points_of(amount, 3_333), expected)
        self.assertEqual(expected, Decimal("41148147777814814777781481477.78"))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            basis_points_of(10.0, 100)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            basis_points_of(Decimal("10"), 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            basis_points_of(Decimal("10"), True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "finite"):
            basis_points_of(Decimal("NaN"), 100)
        with self.assertRaisesRegex(ValueError, "places"):
            basis_points_of(Decimal("10"), 100, places=-1)
        with self.assertRaises(TypeError):
            basis_points_of(Decimal("10"), 100, places=2.0)  # type: ignore[arg-type]


class TestAllocateByBasisPoints(unittest.TestCase):
    def assert_sums_to(self, shares: list[Decimal], total: Decimal) -> None:
        self.assertEqual(sum(shares, Decimal(0)), total)

    def test_even_split_needs_no_rounding(self) -> None:
        shares = allocate_by_basis_points(Decimal("100.00"), [5_000, 2_500, 2_500])
        self.assertEqual(shares, [Decimal("50.00"), Decimal("25.00"), Decimal("25.00")])

    def test_thirds_give_leftover_to_earliest_on_tie(self) -> None:
        shares = allocate_by_basis_points(Decimal("100"), [3_334, 3_333, 3_333])
        self.assertEqual(shares, [Decimal("33.34"), Decimal("33.33"), Decimal("33.33")])
        shares = allocate_by_basis_points(Decimal("1.00"), [3_333, 3_333, 3_334])
        self.assertEqual(shares, [Decimal("0.33"), Decimal("0.33"), Decimal("0.34")])

    def test_largest_remainder_wins(self) -> None:
        # Exact shares in cents: 1.4, 2.6, 6.0 -> floors 1, 2, 6, one cent left.
        shares = allocate_by_basis_points(Decimal("0.10"), [1_400, 2_600, 6_000])
        self.assertEqual(shares, [Decimal("0.01"), Decimal("0.03"), Decimal("0.06")])
        # Exact shares in cents: 0.7, 0.2, 0.1 -> all leftover to the biggest remainder.
        shares = allocate_by_basis_points(Decimal("0.01"), [7_000, 2_000, 1_000])
        self.assertEqual(shares, [Decimal("0.01"), Decimal("0.00"), Decimal("0.00")])

    def test_tie_break_is_by_position(self) -> None:
        shares = allocate_by_basis_points(Decimal("0.01"), [2_500, 2_500, 2_500, 2_500])
        self.assertEqual(shares, [Decimal("0.01")] + [Decimal("0.00")] * 3)
        shares = allocate_by_basis_points(Decimal("0.03"), [2_500, 2_500, 2_500, 2_500])
        self.assertEqual(shares, [Decimal("0.01")] * 3 + [Decimal("0.00")])

    def test_single_recipient_gets_everything(self) -> None:
        self.assertEqual(allocate_by_basis_points(Decimal("9.99"), [10_000]), [Decimal("9.99")])

    def test_zero_weight_gets_nothing(self) -> None:
        shares = allocate_by_basis_points(Decimal("0.05"), [0, 10_000, 0])
        self.assertEqual(shares, [Decimal("0.00"), Decimal("0.05"), Decimal("0.00")])

    def test_zero_total(self) -> None:
        shares = allocate_by_basis_points(Decimal("0"), [3_000, 7_000])
        self.assertEqual([str(share) for share in shares], ["0.00", "0.00"])

    def test_negative_total_sums_exactly(self) -> None:
        shares = allocate_by_basis_points(Decimal("-1.00"), [3_333, 3_333, 3_334])
        # Floors are -0.34 each; the two leftover cents go to the larger remainders.
        self.assertEqual(shares, [Decimal("-0.33"), Decimal("-0.33"), Decimal("-0.34")])
        self.assert_sums_to(shares, Decimal("-1.00"))

    def test_int_total_and_custom_places(self) -> None:
        shares = allocate_by_basis_points(10, [3_333, 3_333, 3_334], places=0)
        self.assertEqual([str(share) for share in shares], ["3", "3", "4"])
        shares = allocate_by_basis_points(Decimal("1"), [3_333, 3_333, 3_334], places=4)
        self.assertEqual(shares, [Decimal("0.3333"), Decimal("0.3333"), Decimal("0.3334")])

    def test_shares_are_quantized(self) -> None:
        shares = allocate_by_basis_points(Decimal("10"), [5_000, 5_000], places=3)
        self.assertEqual([str(share) for share in shares], ["5.000", "5.000"])

    def test_accepts_tuple_weights(self) -> None:
        shares = allocate_by_basis_points(Decimal("1.00"), (6_000, 4_000))
        self.assertEqual(shares, [Decimal("0.60"), Decimal("0.40")])

    def test_sums_exactly_across_many_cases(self) -> None:
        weight_sets = (
            [1] * 10_000,
            [1, 9_999],
            [1_111] * 8 + [1_112],
            [7, 13, 9_980],
            [3_333, 3_333, 3_334],
        )
        totals = (Decimal("0.01"), Decimal("0.99"), Decimal("1234567.89"), Decimal("-77.77"))
        for weights in weight_sets:
            for total in totals:
                with self.subTest(weights=weights[:5], total=total):
                    shares = allocate_by_basis_points(total, weights)
                    self.assertEqual(len(shares), len(weights))
                    self.assert_sums_to(shares, total)

    def test_shares_within_one_unit_of_exact(self) -> None:
        total = Decimal("1234.57")
        weights = [1_234, 4_321, 2_222, 2_223]
        shares = allocate_by_basis_points(total, weights)
        for share, weight in zip(shares, weights):
            exact = total * weight / BASIS_POINTS_PER_WHOLE
            self.assertLess(abs(share - exact), Decimal("0.01"))

    def test_deterministic_and_context_independent(self) -> None:
        total = Decimal("98765432109876543210.99")
        weights = [1_234, 4_321, 2_222, 2_223]
        expected = allocate_by_basis_points(total, weights)
        with localcontext() as ctx:
            ctx.prec = 2
            self.assertEqual(allocate_by_basis_points(total, weights), expected)
        self.assertEqual(allocate_by_basis_points(total, weights), expected)
        self.assert_sums_to(expected, total)

    def test_does_not_mutate_weights(self) -> None:
        weights = [3_333, 3_333, 3_334]
        allocate_by_basis_points(Decimal("1.00"), weights)
        self.assertEqual(weights, [3_333, 3_333, 3_334])

    def test_rejects_total_with_too_many_places(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than 2 decimal places"):
            allocate_by_basis_points(Decimal("1.005"), [10_000])
        with self.assertRaisesRegex(ValueError, "more than 0 decimal places"):
            allocate_by_basis_points(Decimal("1.5"), [10_000], places=0)

    def test_accepts_trailing_zero_places(self) -> None:
        shares = allocate_by_basis_points(Decimal("1.0000"), [5_000, 5_000])
        self.assertEqual(shares, [Decimal("0.50"), Decimal("0.50")])

    def test_rejects_bad_weight_sum(self) -> None:
        for weights in ([5_000, 4_999], [5_000, 5_001], [0]):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "sum to"):
                allocate_by_basis_points(Decimal("1.00"), weights)

    def test_rejects_empty_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            allocate_by_basis_points(Decimal("1.00"), [])

    def test_rejects_negative_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, r"weights_bps\[1\] must be non-negative"):
            allocate_by_basis_points(Decimal("1.00"), [10_001, -1])

    def test_rejects_non_int_weights(self) -> None:
        for bad in (5_000.0, Decimal("5000"), "5000", True):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, r"weights_bps\[0\]"):
                allocate_by_basis_points(Decimal("1.00"), [bad, 5_000])  # type: ignore[list-item]

    def test_rejects_non_sequence_weights(self) -> None:
        for bad in ("10000", b"10000", {10_000}, 10_000, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "sequence"):
                allocate_by_basis_points(Decimal("1.00"), bad)  # type: ignore[arg-type]

    def test_rejects_invalid_total(self) -> None:
        for bad in (1.0, "1.00", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                allocate_by_basis_points(bad, [10_000])  # type: ignore[arg-type]
        for bad in (Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                allocate_by_basis_points(bad, [10_000])

    def test_rejects_invalid_places(self) -> None:
        with self.assertRaisesRegex(ValueError, "places"):
            allocate_by_basis_points(Decimal("1"), [10_000], places=-1)
        with self.assertRaisesRegex(ValueError, "places"):
            allocate_by_basis_points(Decimal("1"), [10_000], places=29)
        with self.assertRaises(TypeError):
            allocate_by_basis_points(Decimal("1"), [10_000], places=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
