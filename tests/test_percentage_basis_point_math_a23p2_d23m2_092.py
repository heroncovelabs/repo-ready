import unittest
from decimal import Decimal, localcontext

from repo_ready.percentage_basis_point_math_a23p2_d23m2_092 import (
    BPS_PER_WHOLE,
    DEFAULT_QUANTUM,
    allocate_by_bps,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class TestAllocateHappyPaths(unittest.TestCase):
    def test_even_split_is_exact(self) -> None:
        shares = allocate_by_bps(D("100.00"), [2500, 2500, 5000])
        self.assertEqual(shares, [D("25.00"), D("25.00"), D("50.00")])

    def test_three_way_split_gives_extra_cent_to_first_on_tie(self) -> None:
        shares = allocate_by_bps(D("100.00"), [3333, 3333, 3334])
        self.assertEqual(shares, [D("33.33"), D("33.33"), D("33.34")])
        self.assertEqual(sum(shares), D("100.00"))

    def test_leftover_goes_to_largest_remainder(self) -> None:
        # 10 cents -> raw 3.333, 3.333, 3.334 cents; the leftover cent goes to index 2
        shares = allocate_by_bps(D("0.10"), [3333, 3333, 3334])
        self.assertEqual(shares, [D("0.03"), D("0.03"), D("0.04")])

    def test_ties_broken_by_lowest_index(self) -> None:
        shares = allocate_by_bps(D("0.01"), [5000, 5000])
        self.assertEqual(shares, [D("0.01"), D("0.00")])
        shares = allocate_by_bps(D("0.02"), [2500, 2500, 2500, 2500])
        self.assertEqual(shares, [D("0.01"), D("0.01"), D("0.00"), D("0.00")])

    def test_single_weight_receives_everything(self) -> None:
        self.assertEqual(allocate_by_bps(D("12.34"), [BPS_PER_WHOLE]), [D("12.34")])

    def test_output_uses_quantum_exponent(self) -> None:
        shares = allocate_by_bps(D("10"), [5000, 5000])
        self.assertEqual([str(share) for share in shares], ["5.00", "5.00"])
        shares = allocate_by_bps(D("10.000"), [5000, 5000])
        self.assertEqual([str(share) for share in shares], ["5.00", "5.00"])

    def test_custom_quantum(self) -> None:
        shares = allocate_by_bps(D("1"), [3333, 3333, 3334], quantum=D("0.001"))
        self.assertEqual(shares, [D("0.333"), D("0.333"), D("0.334")])
        shares = allocate_by_bps(D("100"), [3333, 3333, 3334], quantum=D("1"))
        self.assertEqual(shares, [D("33"), D("33"), D("34")])

    def test_non_power_of_ten_quantum(self) -> None:
        shares = allocate_by_bps(D("1.00"), [3333, 3333, 3334], quantum=D("0.05"))
        self.assertEqual(shares, [D("0.35"), D("0.30"), D("0.35")])
        self.assertEqual(sum(shares), D("1.00"))
        for share in shares:
            self.assertEqual(share % D("0.05"), 0)

    def test_negative_total_is_symmetric(self) -> None:
        positive = allocate_by_bps(D("100.00"), [3333, 3333, 3334])
        negative = allocate_by_bps(D("-100.00"), [3333, 3333, 3334])
        self.assertEqual(negative, [-share for share in positive])
        self.assertEqual(sum(negative), D("-100.00"))

    def test_zero_total(self) -> None:
        self.assertEqual(
            allocate_by_bps(D("0"), [1000, 9000]), [D("0.00"), D("0.00")]
        )
        self.assertEqual(
            allocate_by_bps(D("-0.00"), [1000, 9000]), [D("0.00"), D("0.00")]
        )

    def test_zero_weight_never_receives_leftover(self) -> None:
        shares = allocate_by_bps(D("0.01"), [0, 5000, 0, 5000])
        self.assertEqual(shares, [D("0"), D("0.01"), D("0"), D("0")])

    def test_one_basis_point_weights(self) -> None:
        weights = [1] * 100 + [9900]
        shares = allocate_by_bps(D("1000.00"), weights)
        self.assertEqual(shares[:100], [D("0.10")] * 100)
        self.assertEqual(shares[100], D("990.00"))

    def test_accepts_tuple_weights(self) -> None:
        self.assertEqual(
            allocate_by_bps(D("1.00"), (7000, 3000)), [D("0.70"), D("0.30")]
        )

    def test_default_quantum_is_one_cent(self) -> None:
        self.assertEqual(DEFAULT_QUANTUM, D("0.01"))


class TestAllocateInvariants(unittest.TestCase):
    def test_shares_always_sum_exactly(self) -> None:
        weight_sets = [
            [3333, 3333, 3334],
            [1, 9999],
            [1234, 2345, 3456, 2965],
            [10000, 0],
            [1] * 10000,
        ]
        totals = [D("0.01"), D("0.99"), D("1.00"), D("123456.78"), D("-7.77")]
        for weights in weight_sets:
            for total in totals:
                with self.subTest(weights=weights[:5], total=total):
                    shares = allocate_by_bps(total, weights)
                    self.assertEqual(len(shares), len(weights))
                    self.assertEqual(sum(shares), total)

    def test_each_share_within_one_quantum_of_exact(self) -> None:
        total = D("987.65")
        weights = [1234, 2345, 3456, 2965]
        shares = allocate_by_bps(total, weights)
        for share, weight in zip(shares, weights):
            exact = total * weight / BPS_PER_WHOLE
            with self.subTest(weight=weight):
                self.assertLess(abs(share - exact), DEFAULT_QUANTUM)

    def test_deterministic_across_calls(self) -> None:
        weights = [1111, 2222, 3333, 3334]
        first = allocate_by_bps(D("55.55"), weights)
        for _ in range(5):
            self.assertEqual(allocate_by_bps(D("55.55"), weights), first)

    def test_exact_beyond_context_precision(self) -> None:
        total = D("12345678901234567890123456789012.34")
        with localcontext() as context:
            context.prec = 5
            shares = allocate_by_bps(total, [3333, 3333, 3334])
        self.assertEqual(
            shares,
            [
                D("4114814777781481477778148147777.81"),
                D("4114814777781481477778148147777.81"),
                D("4116049345671604934567160493456.72"),
            ],
        )
        with localcontext() as context:
            context.prec = 100
            self.assertEqual(sum(shares), total)

    def test_does_not_mutate_weights(self) -> None:
        weights = [5000, 5000]
        allocate_by_bps(D("0.01"), weights)
        self.assertEqual(weights, [5000, 5000])


class TestAllocateErrors(unittest.TestCase):
    def test_rejects_non_decimal_total(self) -> None:
        for total in (100, 100.0, "100", None, True):
            with self.subTest(total=total):
                with self.assertRaises(TypeError):
                    allocate_by_bps(total, [10000])  # type: ignore[arg-type]

    def test_rejects_non_finite_total(self) -> None:
        for total in (D("NaN"), D("sNaN"), D("Infinity"), D("-Infinity")):
            with self.subTest(total=total):
                with self.assertRaises(ValueError):
                    allocate_by_bps(total, [10000])

    def test_rejects_total_not_multiple_of_quantum(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a multiple of quantum"):
            allocate_by_bps(D("1.005"), [10000])
        with self.assertRaises(ValueError):
            allocate_by_bps(D("1.01"), [10000], quantum=D("0.05"))

    def test_rejects_invalid_quantum(self) -> None:
        for quantum in (D("0"), D("-0.01"), D("NaN"), D("Infinity")):
            with self.subTest(quantum=quantum):
                with self.assertRaises(ValueError):
                    allocate_by_bps(D("1.00"), [10000], quantum=quantum)
        with self.assertRaises(TypeError):
            allocate_by_bps(D("1.00"), [10000], quantum=0.01)  # type: ignore[arg-type]

    def test_rejects_non_sequence_weights(self) -> None:
        for weights in (None, 10000, "10000", b"\x10", {10000}):
            with self.subTest(weights=weights):
                with self.assertRaises(TypeError):
                    allocate_by_bps(D("1.00"), weights)  # type: ignore[arg-type]

    def test_rejects_empty_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            allocate_by_bps(D("1.00"), [])

    def test_rejects_non_int_weights(self) -> None:
        for bad in (5000.0, D("5000"), "5000", True, None):
            with self.subTest(weight=bad):
                with self.assertRaises(TypeError):
                    allocate_by_bps(D("1.00"), [5000, bad])  # type: ignore[list-item]

    def test_rejects_negative_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            allocate_by_bps(D("1.00"), [11000, -1000])

    def test_rejects_weights_not_summing_to_whole(self) -> None:
        for weights in ([5000, 4999], [5000, 5001], [0, 0]):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "must sum to 10000"):
                    allocate_by_bps(D("1.00"), weights)


if __name__ == "__main__":
    unittest.main()
