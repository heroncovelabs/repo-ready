import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_080 import (
    BudgetLedger,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    to_cents,
)


class _Base(unittest.TestCase):
    def assertBalanced(self, ledger: BudgetLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report["balanced"], report)


class TestCentRounding(_Base):
    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = BudgetLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(ledger.reserve("b", "1.004"), Decimal("1.00"))
        self.assertEqual(ledger.snapshot()["reserved"], "2.01")
        self.assertBalanced(ledger)

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "2.00")
        released = ledger.settle("a", "1.994")
        self.assertEqual(released, Decimal("0.01"))
        self.assertEqual(ledger.snapshot()["settled"], "1.99")
        self.assertBalanced(ledger)

    def test_cap_rounds_to_cents(self) -> None:
        self.assertEqual(BudgetLedger("5.555").cap, Decimal("5.56"))

    def test_int_and_decimal_inputs_are_exact(self) -> None:
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.1") + Decimal("0.2")), Decimal("0.30"))

    def test_floats_are_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(0.1)
        with self.assertRaises(InvalidAmountError):
            BudgetLedger(10.0)

    def test_non_finite_and_garbage_refused(self) -> None:
        for bad in ("NaN", "Infinity", "abc", "", True):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad)


class TestNegativeSign(_Base):
    """The sign is checked on the raw value, before rounding to cents."""

    def test_negative_cap_refused_even_when_rounds_to_zero(self) -> None:
        with self.assertRaises(InvalidAmountError):
            BudgetLedger("-0.004")

    def test_negative_hold_refused_even_when_rounds_to_zero(self) -> None:
        ledger = BudgetLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.audit_log()[-1]["action"], "open")
        self.assertBalanced(ledger)

    def test_negative_charge_refused_even_when_rounds_to_zero(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.snapshot()["settled"], "0.00")
        self.assertBalanced(ledger)

    def test_negative_whole_amounts_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            BudgetLedger("-1")
        ledger = BudgetLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", Decimal("-0.01"))

    def test_zero_amounts_are_allowed(self) -> None:
        ledger = BudgetLedger("0")
        self.assertEqual(ledger.reserve("a", "0"), Decimal("0.00"))
        self.assertEqual(ledger.settle("a", "0"), Decimal("0.00"))
        self.assertBalanced(ledger)


class TestSnapshotAndAudit(_Base):
    def test_snapshot_fields_and_order(self) -> None:
        ledger = BudgetLedger("10")
        self.assertEqual(
            list(ledger.snapshot().items()),
            [("cap", "10.00"), ("reserved", "0.00"), ("settled", "0.00"), ("available", "10.00")],
        )
        ledger.reserve("a", "4")
        ledger.settle("a", "3")
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "3.00", "available": "7.00"},
        )

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list:
            ledger = BudgetLedger("10")
            ledger.reserve("a", "4")
            ledger.reserve("b", "2")
            ledger.settle("a", "5")
            ledger.settle("b", "1")
            return ledger.audit_log()

        first, second = run(), run()
        self.assertEqual(first, second)
        self.assertEqual([e["seq"] for e in first], list(range(1, len(first) + 1)))
        self.assertEqual(
            [(e["action"], e["step_id"], e["amount"]) for e in first],
            [
                ("open", "", "10.00"),
                ("reserve", "a", "4.00"),
                ("reserve", "b", "2.00"),
                ("settle", "a", "5.00"),
                ("excess", "a", "1.00"),
                ("settle", "b", "1.00"),
                ("release", "b", "1.00"),
            ],
        )

    def test_audit_log_returns_copies(self) -> None:
        ledger = BudgetLedger("10")
        ledger.audit_log()[0]["amount"] = "999"
        self.assertEqual(ledger.audit_log()[0]["amount"], "10.00")


class TestPartialRefundOnSettle(_Base):
    def test_partial_refund_returns_remainder(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.settle("a", "3.25"), Decimal("1.75"))
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "3.25", "available": "6.75"},
        )
        self.assertBalanced(ledger)

    def test_exact_settle_releases_nothing(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.settle("a", "5.00"), Decimal("0.00"))
        self.assertNotIn("release", [e["action"] for e in ledger.audit_log()])
        self.assertBalanced(ledger)

    def test_full_refund_when_charge_is_zero(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.settle("a", "0"), Decimal("5.00"))
        self.assertEqual(ledger.available, Decimal("10.00"))
        self.assertBalanced(ledger)

    def test_reconcile_while_steps_are_open_and_settled(self) -> None:
        ledger = BudgetLedger("20")
        ledger.reserve("a", "5.00")
        self.assertBalanced(ledger)  # charged nothing yet, still open
        ledger.reserve("b", "4.00")
        ledger.settle("a", "3.00")  # below hold
        self.assertBalanced(ledger)
        ledger.settle("b", "4.00")  # exactly at hold
        self.assertBalanced(ledger)
        ledger.reserve("c", "6.00")  # left open
        self.assertBalanced(ledger)
        ledger.settle("c", "6.50")  # above hold, covered by free budget
        self.assertBalanced(ledger)


class TestOverBudget(_Base):
    def test_hold_beyond_cap_refused(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot()["reserved"], "7.00")
        self.assertBalanced(ledger)

    def test_hold_exactly_to_cap_allowed(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_charge_above_hold_accepted_when_free_budget_covers_it(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        # free budget is 3; excess of 2 on "a" fits
        self.assertEqual(ledger.settle("a", "6"), Decimal("0.00"))
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "3.00", "settled": "6.00", "available": "1.00"},
        )
        self.assertEqual(ledger.reconcile()["excess"], "2.00")
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        # free budget is 3; excess of 3.01 does not fit
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "7.01")
        # refusal leaves the step open and the books unchanged
        self.assertEqual(ledger.snapshot()["settled"], "0.00")
        self.assertEqual(ledger.snapshot()["reserved"], "7.00")
        self.assertEqual(ledger.reconcile()["excess"], "0.00")
        self.assertBalanced(ledger)

    def test_charge_above_hold_exact_free_budget_boundary(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "10")  # excess 6 == free budget 6
        self.assertEqual(ledger.available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_settled_plus_reserved_never_exceeds_cap(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5.00")
        ledger.reserve("b", "5")
        with self.assertRaises(OverBudgetError):
            ledger.settle("b", "5.01")
        snap = ledger.snapshot()
        self.assertEqual(Decimal(snap["reserved"]) + Decimal(snap["settled"]), Decimal("10.00"))
        self.assertBalanced(ledger)


class TestInvalidTransitions(_Base):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot()["reserved"], "1.00")
        self.assertBalanced(ledger)

    def test_reserving_settled_step_again_refused(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertBalanced(ledger)

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = BudgetLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertEqual(len(ledger.audit_log()), 1)
        self.assertBalanced(ledger)

    def test_double_settle_refused(self) -> None:
        ledger = BudgetLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot()["settled"], "1.00")
        self.assertBalanced(ledger)

    def test_empty_step_id_refused(self) -> None:
        ledger = BudgetLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("", "1")

    def test_negative_hold_does_not_create_step(self) -> None:
        ledger = BudgetLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.004")
        ledger.reserve("a", "1")  # step id still free
        self.assertBalanced(ledger)


if __name__ == "__main__":
    unittest.main()
