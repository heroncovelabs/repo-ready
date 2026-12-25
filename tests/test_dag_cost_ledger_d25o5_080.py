import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_080 import (
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)

D = Decimal


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("30.005"), D("30.01"))
        self.assertEqual(to_cents("30.004"), D("30.00"))
        self.assertEqual(to_cents(0.125), D("0.13"))
        self.assertEqual(to_cents(7), D("7.00"))
        self.assertEqual(to_cents(" 2.5 "), D("2.50"))

    def test_rejects_malformed_values(self) -> None:
        for bad in ("abc", "", "NaN", "Infinity", float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative_bool_and_unsupported_types(self) -> None:
        for bad in (D("-0.01"), -1, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents(0), D("0.00"))


class TestLedgerBalances(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("100")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, D("100.00"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("100.00"))

    def test_reserve_rounds_to_cents(self) -> None:
        ledger = WorkflowCostLedger(100)
        ledger.reserve("fetch", "30.005")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, D("30.01"))
        self.assertEqual(snap.available_usd, D("69.99"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "30.00")
        refund = ledger.settle("fetch", "25.00")
        self.assertEqual(refund, D("5.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("25.00"))
        self.assertEqual(snap.available_usd, D("75.00"))

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        refund = ledger.settle("a", "0.994")
        self.assertEqual(refund, D("0.01"))
        self.assertEqual(ledger.snapshot().settled_usd, D("0.99"))

    def test_release_frees_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), D("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.available_usd, D("10.00"))
        self.assertEqual(snap.reserved_usd, D("0.00"))

    def test_zero_settlement_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", "0"), D("3.00"))
        self.assertEqual(ledger.snapshot().available_usd, D("10.00"))


class TestBudgetRefusal(unittest.TestCase):
    def test_reserve_beyond_available_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot().reserved_usd, D("60.00"))

    def test_reserve_exactly_available_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available_usd, D("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, D("2.00"))

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_reservation_after_settlement_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "0.50")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_release_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_malformed_inputs_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("   ", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve(None, "1")  # type: ignore[arg-type]
        self.assertEqual(ledger.audit_log(), ())


class TestAuditAndReconciliation(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount_usd) for e in log],
            [
                ("reserve", "a", D("3.00")),
                ("reserve", "b", D("2.00")),
                ("settle", "a", D("1.00")),
                ("refund", "a", D("2.00")),
                ("release", "b", D("2.00")),
            ],
        )

    def test_reconcile_balanced_after_mixed_actions(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.reserve("c", "1.50")
        ledger.settle("a", "1")
        ledger.release("b")
        rec = ledger.reconcile()
        self.assertEqual(rec.reserved_total_usd, D("6.50"))
        self.assertEqual(rec.settled_usd, D("1.00"))
        self.assertEqual(rec.released_usd, D("4.00"))
        self.assertEqual(rec.open_usd, D("1.50"))
        self.assertTrue(rec.balanced)

    def test_reconcile_empty_ledger(self) -> None:
        rec = WorkflowCostLedger("5").reconcile()
        self.assertEqual(rec.reserved_total_usd, D("0.00"))
        self.assertEqual(rec.open_usd, D("0.00"))
        self.assertTrue(rec.balanced)


if __name__ == "__main__":
    unittest.main()
