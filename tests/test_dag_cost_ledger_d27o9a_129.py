import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_129 import (
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
)


D = Decimal


class _ReconcileMixin:
    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced, report)
        self.assertEqual(report.difference, D("0.00"))
        self.assertEqual(
            report.holds_total + report.excess_total,
            report.settled + report.released + report.reserved,
        )


class TestBalances(_ReconcileMixin, unittest.TestCase):
    def test_snapshot_starts_at_cap(self) -> None:
        ledger = WorkflowCostLedger("100")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("100.00"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("100.00"))
        self.assertReconciles(ledger)

    def test_reserve_moves_budget_into_holds(self) -> None:
        ledger = WorkflowCostLedger("100")
        snap = ledger.reserve("a", "30.50")
        self.assertEqual(snap.reserved, D("30.50"))
        self.assertEqual(snap.available, D("69.50"))
        self.assertReconciles(ledger)

    def test_reconciles_after_charge_below_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10.00")
        snap = ledger.settle("a", "4.00")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("4.00"))
        self.assertEqual(snap.available, D("96.00"))
        self.assertReconciles(ledger)

    def test_reconciles_after_charge_exactly_at_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10.00")
        snap = ledger.settle("a", "10.00")
        self.assertEqual(snap.settled, D("10.00"))
        self.assertEqual(snap.available, D("90.00"))
        self.assertEqual(ledger.reconcile().released, D("0.00"))
        self.assertEqual(ledger.reconcile().excess_total, D("0.00"))
        self.assertReconciles(ledger)

    def test_reconciles_after_charge_above_hold_within_free_budget(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "10.00")
        snap = ledger.settle("a", "15.00")
        # excess 5.00 paid from free budget
        self.assertEqual(snap.settled, D("15.00"))
        self.assertEqual(snap.reserved, D("10.00"))
        self.assertEqual(snap.available, D("75.00"))
        report = ledger.reconcile()
        self.assertEqual(report.excess_total, D("5.00"))
        self.assertEqual(report.holds_total, D("20.00"))
        self.assertReconciles(ledger)

    def test_reconciles_after_release_of_remainder(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20.00")
        ledger.settle("a", "0.00")  # full release, step abandoned
        report = ledger.reconcile()
        self.assertEqual(report.released, D("20.00"))
        self.assertEqual(report.reserved, D("0.00"))
        self.assertEqual(ledger.available, D("50.00"))
        self.assertReconciles(ledger)

    def test_reconciles_with_step_still_open(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "25.00")
        ledger.reserve("b", "5.00")
        ledger.settle("b", "5.00")
        report = ledger.reconcile()
        self.assertEqual(report.reserved, D("25.00"))
        self.assertEqual(report.holds_total, D("30.00"))
        self.assertReconciles(ledger)

    def test_reconciles_across_mixed_workflow(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "10.00")
        self.assertReconciles(ledger)
        ledger.reserve("b", "20.00")
        self.assertReconciles(ledger)
        ledger.settle("a", "3.00")  # below
        self.assertReconciles(ledger)
        ledger.settle("b", "20.00")  # exact
        self.assertReconciles(ledger)
        ledger.reserve("c", "30.00")
        self.assertReconciles(ledger)
        ledger.settle("c", "33.00")  # above, excess 3.00 from free budget
        self.assertReconciles(ledger)
        ledger.reserve("d", "5.00")  # still open
        self.assertReconciles(ledger)
        report = ledger.reconcile()
        self.assertEqual(report.settled, D("56.00"))
        self.assertEqual(report.released, D("7.00"))
        self.assertEqual(report.excess_total, D("3.00"))
        self.assertEqual(report.reserved, D("5.00"))
        self.assertTrue(report.within_cap)


class TestCentRounding(unittest.TestCase):
    def test_half_up_rounding_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, D("10.01"))
        ledger.reserve("a", "1.004")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        ledger.reserve("b", "1.005")
        self.assertEqual(ledger.snapshot().reserved, D("2.01"))

    def test_int_and_decimal_inputs_are_exact(self) -> None:
        ledger = WorkflowCostLedger(7)
        ledger.reserve("a", D("0.10"))
        ledger.reserve("b", 2)
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("7.00"))
        self.assertEqual(snap.reserved, D("2.10"))
        self.assertEqual(snap.available, D("4.90"))

    def test_decimal_sums_are_exact_with_no_float_drift(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_rounding_applies_to_charge(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "2.345")
        self.assertEqual(ledger.snapshot().settled, D("2.35"))
        self.assertEqual(ledger.reconcile().released, D("2.65"))
        self.assertEqual(ledger.snapshot().available, D("97.65"))

    def test_rounding_up_into_excess_is_counted(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.004")  # rounds to 5.00: exact at hold
        self.assertEqual(ledger.reconcile().excess_total, D("0.00"))
        ledger.reserve("b", "5.00")
        ledger.settle("b", "5.005")  # rounds to 5.01: excess 0.01
        self.assertEqual(ledger.reconcile().excess_total, D("0.01"))
        self.assertTrue(ledger.reconcile().balanced)


class TestPartialRefunds(_ReconcileMixin, unittest.TestCase):
    def test_partial_refund_returns_remainder_to_available(self) -> None:
        ledger = WorkflowCostLedger("40")
        ledger.reserve("a", "30")
        snap = ledger.settle("a", "12.25")
        self.assertEqual(snap.available, D("27.75"))
        self.assertEqual(ledger.reconcile().released, D("17.75"))
        self.assertReconciles(ledger)

    def test_refund_allows_new_reservation(self) -> None:
        ledger = WorkflowCostLedger("40")
        ledger.reserve("a", "30")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "15")
        ledger.settle("a", "5")
        ledger.reserve("b", "30")  # 25 refunded + 10 free
        self.assertEqual(ledger.snapshot().reserved, D("30.00"))
        self.assertReconciles(ledger)


class TestOverBudget(_ReconcileMixin, unittest.TestCase):
    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertReconciles(ledger)

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_beyond_free_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        # free budget is 0; excess of 0.01 cannot be covered
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "6.01")
        # ledger unchanged: still open and not settled
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("10.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertReconciles(ledger)
        # the step can still be settled within its hold
        ledger.settle("a", "6")
        self.assertReconciles(ledger)

    def test_charge_above_hold_within_free_budget_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "9.99")  # 3.99 excess, free budget 4.00
        self.assertEqual(ledger.snapshot().available, D("0.01"))
        self.assertEqual(ledger.reconcile().excess_total, D("3.99"))
        self.assertReconciles(ledger)

    def test_excess_cannot_break_cap_for_other_open_holds(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.reserve("b", "5")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "5.50")  # would use b's hold
        self.assertTrue(ledger.reconcile().within_cap)
        self.assertReconciles(ledger)


class TestInvalidInputs(unittest.TestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_negative_reserve_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.snapshot().reserved, D("5.00"))

    def test_float_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)

    def test_non_finite_and_malformed_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1")


class TestInvalidTransitions(_ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciles(ledger)

    def test_reserving_settled_step_again_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertReconciles(ledger)

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_settling_twice_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertReconciles(ledger)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_complete(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        ledger.settle("a", "12")
        ledger.settle("b", "4")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "settle"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount, D("12.00"))
        self.assertEqual(log[2].excess, D("2.00"))
        self.assertEqual(log[2].released, D("0.00"))
        self.assertEqual(log[3].released, D("6.00"))
        self.assertEqual(log[3].excess, D("0.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("zzz", "1")
        self.assertEqual(len(ledger.audit_log), 1)

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("a", "7.33")
            ledger.settle("a", "2.11")
            return [ledger.snapshot(), ledger.audit_log]

        self.assertEqual(run(), run())

    def test_ledger_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, ValueError))


if __name__ == "__main__":
    unittest.main()
