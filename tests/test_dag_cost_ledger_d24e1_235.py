import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_235 import (
    BudgetExceededError,
    DuplicateReservationError,
    InvalidAmountError,
    LedgerError,
    LedgerReconciliationError,
    UnreservedStepError,
    WorkflowCostLedger,
)


class TestWorkflowCostLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("wf-1", "10.00")

    def test_initial_snapshot(self) -> None:
        snap = self.ledger.snapshot()
        self.assertEqual(snap.cap_usd, Decimal("10.00"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))

    def test_reserve_and_settle_full_amount(self) -> None:
        self.ledger.reserve("a", "4.00")
        snap = self.ledger.settle("a", "4.00")
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("4.00"))
        self.assertEqual(snap.available_usd, Decimal("6.00"))

    def test_partial_refund_on_settlement_releases_remainder(self) -> None:
        self.ledger.reserve("a", "5.00")
        snap = self.ledger.settle("a", "3.25")
        self.assertEqual(snap.settled_usd, Decimal("3.25"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("6.75"))
        actions = [(e.action, e.amount_usd) for e in self.ledger.audit_log]
        self.assertEqual(
            actions,
            [
                ("reserve", Decimal("5.00")),
                ("settle", Decimal("3.25")),
                ("release", Decimal("1.75")),
            ],
        )

    def test_settle_zero_refunds_whole_hold(self) -> None:
        self.ledger.reserve("a", "2.00")
        snap = self.ledger.settle("a", 0)
        self.assertEqual(snap.available_usd, Decimal("10.00"))
        self.assertEqual(self.ledger.audit_log[-1].amount_usd, Decimal("2.00"))

    def test_cent_rounding_half_up(self) -> None:
        self.ledger.reserve("a", "0.005")
        self.ledger.reserve("b", "0.004")
        snap = self.ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.01"))
        self.ledger.settle("a", "0.005")
        self.assertEqual(self.ledger.snapshot().settled_usd, Decimal("0.01"))
        ledger = WorkflowCostLedger("wf", "5.00")
        ledger.reserve("x", "2.00")
        self.assertEqual(ledger.settle("x", "1.005").settled_usd, Decimal("1.01"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("3.99"))

    def test_rounded_amount_still_respects_cap(self) -> None:
        ledger = WorkflowCostLedger("wf", "1.00")
        ledger.reserve("a", "0.999")  # rounds to 1.00 exactly
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "0.01")

    def test_reserve_exact_cap_is_allowed(self) -> None:
        self.ledger.reserve("a", "10.00")
        self.assertEqual(self.ledger.snapshot().available_usd, Decimal("0.00"))

    def test_over_budget_refusal_on_reserve(self) -> None:
        self.ledger.reserve("a", "7.00")
        with self.assertRaises(BudgetExceededError):
            self.ledger.reserve("b", "3.01")
        self.assertEqual(self.ledger.snapshot().reserved_usd, Decimal("7.00"))
        self.assertEqual(len(self.ledger.audit_log), 1)

    def test_over_budget_refusal_counts_settled_charges(self) -> None:
        self.ledger.reserve("a", "8.00")
        self.ledger.settle("a", "8.00")
        with self.assertRaises(BudgetExceededError):
            self.ledger.reserve("b", "2.01")
        self.ledger.reserve("b", "2.00")
        self.assertEqual(self.ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settle_above_reservation_is_refused(self) -> None:
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            self.ledger.settle("a", "1.01")
        self.assertEqual(self.ledger.snapshot().reserved_usd, Decimal("1.00"))

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", "-1.00")
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", "-0.001")
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            self.ledger.settle("a", "-0.01")
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("wf", "-5")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            self.ledger.reserve("a", "1.00")

    def test_reserving_settled_step_rejected(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            self.ledger.reserve("a", "1.00")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(UnreservedStepError):
            self.ledger.settle("missing", "1.00")

    def test_double_settle_rejected(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.settle("a", "0.50")
        with self.assertRaises(UnreservedStepError):
            self.ledger.settle("a", "0.10")

    def test_release_cancels_hold(self) -> None:
        self.ledger.reserve("a", "4.00")
        snap = self.ledger.release("a")
        self.assertEqual(snap.available_usd, Decimal("10.00"))
        with self.assertRaises(UnreservedStepError):
            self.ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            self.ledger.settle("a", "1.00")

    def test_invalid_types_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", 1.5)
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", True)
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", "abc")
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", "NaN")
        with self.assertRaises(InvalidAmountError):
            self.ledger.reserve("a", None)
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("wf", 0.1)

    def test_invalid_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.settle(None, "1.00")

    def test_audit_log_is_ordered_and_immutable(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.reserve("b", "2.00")
        self.ledger.settle("a", "1.00")
        self.ledger.release("b")
        seqs = [e.seq for e in self.ledger.audit_log]
        self.assertEqual(seqs, [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in self.ledger.audit_log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertIsInstance(self.ledger.audit_log, tuple)

    def test_failed_operations_do_not_log(self) -> None:
        self.ledger.reserve("a", "1.00")
        for call in (
            lambda: self.ledger.reserve("a", "1.00"),
            lambda: self.ledger.settle("zzz", "1.00"),
            lambda: self.ledger.reserve("b", "100.00"),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(len(self.ledger.audit_log), 1)

    def test_reconcile_matches_balances(self) -> None:
        self.ledger.reserve("a", "3.00")
        self.ledger.reserve("b", "2.00")
        self.ledger.settle("a", "1.10")
        snap = self.ledger.reconcile()
        self.assertEqual(snap, self.ledger.snapshot())
        self.assertEqual(snap.available_usd, Decimal("10.00") - Decimal("2.00") - Decimal("1.10"))

    def test_reconcile_detects_mismatch(self) -> None:
        self.ledger.reserve("a", "3.00")
        self.ledger._holds["a"] = Decimal("2.00")
        with self.assertRaises(LedgerReconciliationError):
            self.ledger.reconcile()

    def test_snapshot_is_deterministic(self) -> None:
        other = WorkflowCostLedger("wf-1", Decimal("10"))
        for ledger in (self.ledger, other):
            ledger.reserve("a", "1.234")
            ledger.settle("a", "1.2")
        self.assertEqual(self.ledger.snapshot(), other.snapshot())
        self.assertEqual(self.ledger.audit_log, other.audit_log)


if __name__ == "__main__":
    unittest.main()
