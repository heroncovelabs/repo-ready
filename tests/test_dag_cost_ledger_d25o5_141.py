import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_141 import (
    LedgerError,
    OverBudgetError,
    ReconciliationError,
    WorkflowCostLedger,
)


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_updates_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.00"))
        self.assertEqual(snap.reserved, Decimal("4.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("6.00"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger(Decimal("10"))
        ledger.reserve("build", Decimal("4.00"))
        released = ledger.settle("build", "2.50")
        self.assertEqual(released, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("7.50"))

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("test", 2)
        self.assertEqual(ledger.settle("test", 2), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))

    def test_zero_charge_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("lint", "1.00")
        self.assertEqual(ledger.settle("lint", "0"), Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("1.00"))

    def test_cent_rounding_half_up(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.005")
        ledger.reserve("b", "0.004")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.01"))
        self.assertEqual(ledger.settle("a", "0.995"), Decimal("0.01"))
        self.assertEqual(ledger.settle("b", "0.004"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_int_and_decimal_inputs_accepted(self) -> None:
        ledger = WorkflowCostLedger(Decimal("3.00"))
        ledger.reserve(" plan ", 1)
        self.assertEqual(ledger.audit_log()[0].step_id, "plan")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))


class TestBudgetRefusal(unittest.TestCase):
    def test_reserve_over_cap_refused_and_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("7.00"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "9.00")
        ledger.settle("a", "9.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_frees_budget(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))

    def test_zero_cap_refuses_any_positive_hold(self) -> None:
        ledger = WorkflowCostLedger("0")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "0.01")
        ledger.reserve("a", "0")


class TestInvalidInputs(unittest.TestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_float_and_bool_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in (0.5, True):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(1.5)

    def test_malformed_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_duplicate_after_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unknown_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "0")

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("2.00"))

    def test_settle_above_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.00"))
        self.assertEqual(ledger.settle("a", "3"), Decimal("0.00"))


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")
        ledger.settle("a", "1.25")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("settle", "a")])
        self.assertEqual(log[2].amount, Decimal("1.25"))
        self.assertEqual(log[2].released, Decimal("2.75"))
        self.assertEqual(log[0].released, Decimal("0.00"))

    def test_rejected_actions_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log(), ())

    def test_reconcile_matches_running_totals(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.10")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "4.00")
        snap = ledger.reconcile()
        self.assertEqual(snap, ledger.snapshot())
        self.assertEqual(snap.reserved, Decimal("3.00"))
        self.assertEqual(snap.settled, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("3.00"))

    def test_reconcile_detects_tampering(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger._reserved = Decimal("5.00")
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


if __name__ == "__main__":
    unittest.main()
