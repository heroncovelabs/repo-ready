import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_105 import (
    BudgetExceededError,
    LedgerError,
    WorkflowLedger,
)


class _Base(unittest.TestCase):
    def assertReconciles(self, ledger: WorkflowLedger) -> None:
        totals = ledger.reconcile()
        lhs = Decimal(totals["holds_usd"]) + Decimal(totals["excess_usd"])
        rhs = (
            Decimal(totals["settled_usd"])
            + Decimal(totals["released_usd"])
            + Decimal(totals["on_hold_usd"])
        )
        self.assertEqual(lhs, rhs)


class TestBalances(_Base):
    def test_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap_usd": "10.00",
            "reserved_usd": "4.00",
            "settled_usd": "0.00",
            "available_usd": "6.00",
        })

    def test_snapshot_is_deterministic(self) -> None:
        def build() -> dict:
            ledger = WorkflowLedger(Decimal("5"))
            ledger.reserve("x", "1.10")
            ledger.settle("x", "0.90")
            return ledger.snapshot().as_dict()

        self.assertEqual(build(), build())

    def test_audit_log_is_ordered_and_numbered(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "1.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log], [
            ("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b"),
        ])
        self.assertEqual(log[-1].available_usd, "9.00")

    def test_rejected_operation_leaves_no_audit_entry(self) -> None:
        ledger = WorkflowLedger("1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log, ())


class TestCentRounding(_Base):
    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.reserved, Decimal("1.01"))

    def test_hold_below_half_cent_rounds_down(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.004")
        self.assertEqual(ledger.reserved, Decimal("1.00"))

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.125")
        self.assertEqual(ledger.settled, Decimal("1.13"))
        self.assertEqual(ledger.released, Decimal("0.87"))
        self.assertReconciles(ledger)

    def test_cap_rounds_to_cents(self) -> None:
        self.assertEqual(WorkflowLedger("10.005").cap, Decimal("10.01"))

    def test_decimal_arithmetic_is_exact(self) -> None:
        ledger = WorkflowLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.reserved, Decimal("1.00"))
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_float_inputs_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger(10.0)
        ledger = WorkflowLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)
        ledger.reserve("b", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("b", 0.5)


class TestNegativeAmounts(_Base):
    def test_negative_zero_point_zero_zero_four_cap_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger("-0.004")

    def test_negative_zero_point_zero_zero_four_hold_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.reserved, Decimal("0"))
        self.assertEqual(ledger.audit_log, ())

    def test_negative_zero_point_zero_zero_four_charge_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertReconciles(ledger)

    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger("-1.00")

    def test_negative_hold_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger("10.00").reserve("a", "-1")

    def test_negative_charge_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")

    def test_non_finite_amounts_are_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        with self.assertRaises(LedgerError):
            WorkflowLedger("inf")

    def test_unparseable_amount_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger("ten")


class TestSettlement(_Base):
    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.25")
        self.assertEqual(ledger.settled, Decimal("1.25"))
        self.assertEqual(ledger.released, Decimal("1.75"))
        self.assertEqual(ledger.reserved, Decimal("0"))
        self.assertEqual(ledger.available, Decimal("8.75"))
        self.assertEqual(ledger.step_state("a"), "settled")
        self.assertReconciles(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.00")
        self.assertEqual(ledger.settled, Decimal("3.00"))
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual(ledger.excess, Decimal("0.00"))
        self.assertEqual(ledger.available, Decimal("7.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "3.00")  # excess 1.00; available is 6.00
        self.assertEqual(ledger.settled, Decimal("3.00"))
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual(ledger.excess, Decimal("1.00"))
        self.assertEqual(ledger.reserved, Decimal("2.00"))
        self.assertEqual(ledger.available, Decimal("5.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_refused_when_excess_exceeds_free_budget(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "7.00")  # available is now 1.00
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "3.01")  # excess 1.01 > 1.00
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertEqual(ledger.reserved, Decimal("9.00"))
        self.assertEqual(ledger.settled, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_exactly_filling_budget_is_accepted(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "7.00")
        ledger.settle("a", "3.00")  # excess 1.00 == available
        self.assertEqual(ledger.available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_partial_settlement_rounds_charge_then_refunds_rest(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "0.10")
        ledger.settle("a", "0.104")  # charge rounds to 0.10, no refund
        self.assertEqual(ledger.settled, Decimal("0.10"))
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_settled_excess_is_recorded_in_audit(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.50")
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.amount_usd, "1.50")
        self.assertEqual(entry.excess_usd, "0.50")
        self.assertEqual(entry.released_usd, "0.00")


class TestRelease(_Base):
    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.release("a")
        self.assertEqual(ledger.reserved, Decimal("0.00"))
        self.assertEqual(ledger.released, Decimal("4.00"))
        self.assertEqual(ledger.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), "released")
        self.assertReconciles(ledger)


class TestReconciliation(_Base):
    def test_balances_after_every_kind_of_step(self) -> None:
        ledger = WorkflowLedger("20.00")
        self.assertReconciles(ledger)
        ledger.reserve("below", "3.00")
        self.assertReconciles(ledger)  # open
        ledger.settle("below", "1.00")
        self.assertReconciles(ledger)  # charged below
        ledger.reserve("exact", "2.00")
        ledger.settle("exact", "2.00")
        self.assertReconciles(ledger)  # charged exactly at hold
        ledger.reserve("above", "2.00")
        ledger.settle("above", "2.50")
        self.assertReconciles(ledger)  # charged above hold
        ledger.reserve("freed", "4.00")
        ledger.release("freed")
        self.assertReconciles(ledger)  # released
        ledger.reserve("open", "5.00")
        self.assertReconciles(ledger)  # still open
        self.assertEqual(ledger.snapshot().as_dict(), {
            "cap_usd": "20.00",
            "reserved_usd": "5.00",
            "settled_usd": "5.50",
            "available_usd": "9.50",
        })
        totals = ledger.reconcile()
        self.assertEqual(totals["holds_usd"], "16.00")
        self.assertEqual(totals["excess_usd"], "0.50")
        self.assertEqual(totals["settled_usd"], "5.50")
        self.assertEqual(totals["released_usd"], "6.00")
        self.assertEqual(totals["on_hold_usd"], "5.00")

    def test_reconcile_counts_excess(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "2.00")
        self.assertEqual(ledger.reconcile()["excess_usd"], "1.00")
        self.assertReconciles(ledger)


class TestInvalidTransitions(_Base):
    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.reserved, Decimal("1.00"))

    def test_reusing_settled_step_id_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")

    def test_releasing_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.settled, Decimal("1.00"))
        self.assertReconciles(ledger)

    def test_settle_after_release_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")

    def test_double_release_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertEqual(ledger.released, Decimal("2.00"))
        self.assertReconciles(ledger)

    def test_empty_step_id_is_rejected(self) -> None:
        ledger = WorkflowLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve(None, "1.00")  # type: ignore[arg-type]


class TestOverBudget(_Base):
    def test_hold_exceeding_cap_is_refused(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.reserved, Decimal("6.00"))
        self.assertEqual(ledger.step_state("b"), None)
        self.assertReconciles(ledger)

    def test_hold_exactly_equal_to_available_is_accepted(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap_for_new_holds(self) -> None:
        ledger = WorkflowLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "5.01")

    def test_budget_error_is_a_ledger_error(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))


if __name__ == "__main__":
    unittest.main()
