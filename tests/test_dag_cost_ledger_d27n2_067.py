import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_067 import (
    BudgetExceededError,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    ReconciliationError,
    UnknownStepError,
    WorkflowCostLedger,
)


class LedgerTestCase(unittest.TestCase):
    def assertReconciled(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced)


class TestBalances(LedgerTestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("100")
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap": "100.00", "reserved": "0.00", "settled": "0.00", "available": "100.00",
        })
        self.assertEqual(ledger.audit_log, ())

    def test_reserve_and_settle_track_balances(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "40.00")
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (Decimal("40.00"), Decimal("0.00"), Decimal("60.00")))
        ledger.settle("a", "30.00")
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (Decimal("0.00"), Decimal("30.00"), Decimal("70.00")))

    def test_decimal_is_exact_no_float_drift(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> list:
            ledger = WorkflowCostLedger("50")
            ledger.reserve("a", "10")
            ledger.settle("a", "7.5")
            return [e.snapshot.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())


class TestCentRounding(LedgerTestCase):
    def test_cap_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(WorkflowCostLedger("10.005").snapshot().cap, Decimal("10.01"))
        self.assertEqual(WorkflowCostLedger("10.004").snapshot().cap, Decimal("10.00"))

    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.01"))

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1.005")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.01"))
        self.assertEqual(ledger.snapshot().available, Decimal("8.99"))
        self.assertReconciled(ledger)

    def test_int_and_str_inputs_accepted(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", "1.5")
        ledger.settle("a", 1)
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", 0.5)

    def test_non_finite_and_garbage_rejected(self) -> None:
        for bad in ("NaN", "Infinity", "abc", True, None):
            with self.assertRaises(InvalidAmountError, msg=repr(bad)):
                WorkflowCostLedger(bad)


class TestNegativeAmountsSignBeforeRounding(LedgerTestCase):
    def test_negative_cap_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-1")

    def test_minus_point_004_cap_refused(self) -> None:
        # Rounding -0.004 gives -0.00, which must not be accepted as a cap.
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-0.004")

    def test_minus_point_004_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.audit_log, ())
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))

    def test_minus_point_004_charge_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.004")
        # Step stays open and the books are unchanged.
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_zero_hold_after_rounding_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "0.004")

    def test_zero_charge_allowed_and_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertReconciled(ledger)


class TestPartialRefunds(LedgerTestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "25.00")
        ledger.settle("a", "10.50")
        report = ledger.reconcile()
        self.assertEqual(report.released, Decimal("14.50"))
        self.assertEqual(report.settled, Decimal("10.50"))
        self.assertEqual(ledger.audit_log[-1].refund, Decimal("14.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("89.50"))

    def test_settle_exactly_at_hold_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "25.00")
        ledger.settle("a", "25.00")
        report = ledger.reconcile()
        self.assertEqual(report.released, Decimal("0.00"))
        self.assertEqual(report.excess, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("75.00"))
        self.assertReconciled(ledger)

    def test_release_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30")
        ledger.release("a")
        report = ledger.reconcile()
        self.assertEqual(report.released, Decimal("30.00"))
        self.assertEqual(report.still_on_hold, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("100.00"))
        self.assertReconciled(ledger)


class TestOverHoldCharges(LedgerTestCase):
    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "15")  # excess 5 covered by 90 free
        report = ledger.reconcile()
        self.assertEqual(report.excess, Decimal("5.00"))
        self.assertEqual(report.settled, Decimal("15.00"))
        self.assertEqual(report.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("85.00"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_refused_when_free_budget_insufficient(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "85")  # free budget now 5.00
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "15.01")  # excess 5.01 > 5.00
        # Refused: step still open, nothing changed.
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("95.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_exactly_covered_by_free_budget(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "85")  # free budget 5.00
        ledger.settle("a", "15.00")  # excess 5.00 exactly covered
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_reconcile_after_every_step_kind(self) -> None:
        ledger = WorkflowCostLedger("100")
        self.assertReconciled(ledger)              # empty
        ledger.reserve("below", "20")
        self.assertReconciled(ledger)              # open hold
        ledger.reserve("exact", "10")
        self.assertReconciled(ledger)
        ledger.reserve("above", "10")
        self.assertReconciled(ledger)
        ledger.reserve("released", "5")
        self.assertReconciled(ledger)
        ledger.settle("below", "12")               # charged below hold
        self.assertReconciled(ledger)
        ledger.settle("exact", "10")               # charged exactly at hold
        self.assertReconciled(ledger)
        ledger.settle("above", "14")               # charged above hold
        self.assertReconciled(ledger)
        ledger.release("released")                 # released
        self.assertReconciled(ledger)
        report = ledger.reconcile()
        self.assertEqual(report.holds + report.excess,
                         report.settled + report.released + report.still_on_hold)
        self.assertEqual(report.excess, Decimal("4.00"))
        self.assertEqual(report.released, Decimal("8.00") + Decimal("5.00"))
        self.assertEqual(report.still_on_hold, Decimal("0.00"))

    def test_reconcile_detects_corrupted_books(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger._steps["a"].refund = Decimal("0.00")  # drop the refund: books no longer balance
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


class TestOverBudgetRefusal(LedgerTestCase):
    def test_reserve_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().available, Decimal("20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_reserve_refused_when_settled_spend_consumes_budget(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "40")
        ledger.settle("a", "40")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "10.01")
        ledger.reserve("b", "10")
        self.assertReconciled(ledger)

    def test_zero_cap_refuses_any_hold(self) -> None:
        ledger = WorkflowCostLedger("0")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "0.01")


class TestInvalidTransitions(LedgerTestCase):
    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1")

    def test_release_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_reservation_duplicate_after_settlement_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))
        self.assertReconciled(ledger)

    def test_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_release_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_blank_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("  ", "1")

    def test_refused_operations_leave_no_audit_entry(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        for call in (
            lambda: ledger.reserve("a", "1"),
            lambda: ledger.settle("ghost", "1"),
            lambda: ledger.reserve("b", "100"),
        ):
            with self.assertRaises(Exception):
                call()
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve"])


class TestAuditLog(LedgerTestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "4")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount, Decimal("4.00"))
        self.assertEqual(log[2].refund, Decimal("6.00"))
        self.assertEqual(log[-1].snapshot.as_dict(), {
            "cap": "100.00", "reserved": "0.00", "settled": "4.00", "available": "96.00",
        })

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
