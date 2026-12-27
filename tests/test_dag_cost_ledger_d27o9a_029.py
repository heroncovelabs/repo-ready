import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_029 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def D(text: str) -> Decimal:
    return Decimal(text)


class ReconcileMixin:
    def assertReconciled(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)
        self.assertEqual(
            rec.holds_total + rec.excess_total,
            rec.settled_total + rec.released_total + rec.open_holds,
        )


class TestBalances(ReconcileMixin, unittest.TestCase):
    """C1: cap, holds, settled charges and released remainders in Decimal."""

    def test_snapshot_tracks_cap_reserved_settled_and_available(self) -> None:
        ledger = WorkflowCostLedger(D("100.00"))
        snap = ledger.reserve("a", D("40.00"))
        self.assertEqual(snap, BalanceSnapshot(D("100.00"), D("40.00"), D("0.00"), D("60.00")))
        snap = ledger.settle("a", D("30.00"))
        self.assertEqual(snap, BalanceSnapshot(D("100.00"), D("0.00"), D("30.00"), D("70.00")))
        self.assertReconciled(ledger)

    def test_all_values_are_decimal(self) -> None:
        ledger = WorkflowCostLedger(10)
        snap = ledger.reserve("a", 3)
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)
        self.assertEqual(snap.cap, D("10.00"))

    def test_float_inputs_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.5)
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.0)
        self.assertEqual(ledger.audit_log, ())

    def test_bool_and_non_finite_inputs_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(True)
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("NaN"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("Infinity"))


class TestCentRounding(ReconcileMixin, unittest.TestCase):
    """C4: exact cent rounding, half-up."""

    def test_half_cent_rounds_up(self) -> None:
        ledger = WorkflowCostLedger(D("1.005"))
        self.assertEqual(ledger.snapshot().cap, D("1.01"))

    def test_below_half_cent_rounds_down(self) -> None:
        ledger = WorkflowCostLedger(D("1.004"))
        self.assertEqual(ledger.snapshot().cap, D("1.00"))

    def test_hold_is_rounded_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        snap = ledger.reserve("a", D("1.235"))
        self.assertEqual(snap.reserved, D("1.24"))
        self.assertEqual(snap.available, D("8.76"))
        self.assertReconciled(ledger)

    def test_settle_rounds_actual_half_up(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("2.00"))
        snap = ledger.settle("a", D("0.125"))
        self.assertEqual(snap.settled, D("0.13"))
        log = ledger.audit_log[-1]
        self.assertEqual(log.released, D("1.87"))
        self.assertReconciled(ledger)

    def test_rounding_does_not_break_reconciliation(self) -> None:
        ledger = WorkflowCostLedger(D("100"))
        ledger.reserve("a", D("0.335"))
        ledger.reserve("b", D("0.335"))
        ledger.settle("a", D("0.005"))
        ledger.settle("b", D("0.335"))
        self.assertReconciled(ledger)
        self.assertEqual(ledger.snapshot().settled, D("0.35"))  # 0.01 + 0.34


class TestPartialRefunds(ReconcileMixin, unittest.TestCase):
    """C4: partial refunds on settlement (charge below hold)."""

    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger(D("50"))
        ledger.reserve("a", D("20.00"))
        snap = ledger.settle("a", D("12.50"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("12.50"))
        self.assertEqual(snap.available, D("37.50"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.released, D("7.50"))
        self.assertEqual(entry.excess, D("0.00"))
        self.assertReconciled(ledger)

    def test_charge_of_zero_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger(D("50"))
        ledger.reserve("a", D("20.00"))
        snap = ledger.settle("a", D("0"))
        self.assertEqual(snap.available, D("50.00"))
        self.assertEqual(ledger.audit_log[-1].released, D("20.00"))
        self.assertReconciled(ledger)

    def test_reconcile_after_each_kind_of_step(self) -> None:
        ledger = WorkflowCostLedger(D("100"))
        ledger.reserve("below", D("10.00"))
        self.assertReconciled(ledger)  # open hold only
        ledger.reserve("exact", D("10.00"))
        self.assertReconciled(ledger)
        ledger.reserve("above", D("10.00"))
        self.assertReconciled(ledger)
        ledger.settle("below", D("4.00"))  # charged below hold
        self.assertReconciled(ledger)
        ledger.settle("exact", D("10.00"))  # charged exactly at hold
        self.assertReconciled(ledger)
        ledger.settle("above", D("13.00"))  # charged above hold, accepted
        self.assertReconciled(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds_total, D("30.00"))
        self.assertEqual(rec.excess_total, D("3.00"))
        self.assertEqual(rec.settled_total, D("27.00"))
        self.assertEqual(rec.released_total, D("6.00"))
        self.assertEqual(rec.open_holds, D("0.00"))


class TestOverHoldCharge(ReconcileMixin, unittest.TestCase):
    """Charge above hold: accepted when free budget covers the excess."""

    def test_charge_exactly_at_hold_has_no_excess(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4.00"))
        snap = ledger.settle("a", D("4.00"))
        self.assertEqual(snap.settled, D("4.00"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.excess, D("0.00"))
        self.assertEqual(entry.released, D("0.00"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4.00"))
        snap = ledger.settle("a", D("6.00"))
        self.assertEqual(snap.settled, D("6.00"))
        self.assertEqual(snap.available, D("4.00"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.excess, D("2.00"))
        self.assertEqual(ledger.reconcile().excess_total, D("2.00"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_refused_when_free_budget_insufficient(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4.00"))
        ledger.reserve("b", D("5.00"))  # other step's hold reduces free budget
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("6.00"))  # excess 2.00 > free 1.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.step_status("a"), "reserved")
        self.assertEqual(len(ledger.audit_log), 2)
        self.assertReconciled(ledger)

    def test_excess_counts_against_other_steps_reservations(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4.00"))
        ledger.settle("a", D("9.00"))  # excess 5.00 accepted, free was 6.00
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("1.01"))  # only 1.00 available
        ledger.reserve("b", D("1.00"))
        self.assertReconciled(ledger)


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    """C2: refuse holds past the cap."""

    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("7.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("3.01"))
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertEqual(ledger.step_status("b"), "unreserved")
        self.assertReconciled(ledger)

    def test_reserve_exactly_remaining_budget_is_allowed(self) -> None:
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("7.00"))
        snap = ledger.reserve("b", D("3.00"))
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciled(ledger)

    def test_over_commit_with_settled_spend_is_refused(self) -> None:
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("10.00"))
        ledger.settle("a", D("2.00"))  # releases 8.00
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("8.01"))
        ledger.reserve("b", D("8.00"))
        self.assertReconciled(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    """C2/C4: invalid transitions and inputs are refused without side effects."""

    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("-0.01"))

    def test_negative_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-1.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_negative_actual_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("-0.01"))
        self.assertEqual(ledger.step_status("a"), "reserved")
        self.assertReconciled(ledger)

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("1.00"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciled(ledger)

    def test_reservation_of_settled_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1.00"))
        ledger.settle("a", D("1.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("1.00"))
        self.assertReconciled(ledger)

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", D("1.00"))
        self.assertEqual(ledger.audit_log, ())
        self.assertReconciled(ledger)

    def test_settling_twice_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("3.00"))
        ledger.settle("a", D("1.00"))
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("1.00"))
        self.assertEqual(ledger.snapshot(), before)
        self.assertReconciled(ledger)

    def test_empty_step_id_is_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", D("1.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("", D("1.00"))


class TestAuditLog(ReconcileMixin, unittest.TestCase):
    """C3: deterministic snapshots and ordered audit entries."""

    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger(D("20"))
        ledger.reserve("fetch", D("5.00"))
        ledger.reserve("build", D("10.00"))
        ledger.settle("fetch", D("4.50"))
        ledger.settle("build", D("11.00"))
        return ledger

    def test_entries_are_ordered_with_sequence_numbers(self) -> None:
        log = self._run().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("settle", "build")],
        )

    def test_entry_fields_record_balances_after_each_step(self) -> None:
        log = self._run().audit_log
        self.assertEqual(log[0].reserved_after, D("5.00"))
        self.assertEqual(log[0].available_after, D("15.00"))
        self.assertEqual(log[2].released, D("0.50"))
        self.assertEqual(log[2].settled_after, D("4.50"))
        self.assertEqual(log[3].excess, D("1.00"))
        self.assertEqual(log[3].settled_after, D("15.50"))
        self.assertEqual(log[3].reserved_after, D("0.00"))
        self.assertEqual(log[3].available_after, D("4.50"))

    def test_runs_are_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)
        self.assertEqual(self._run().snapshot(), self._run().snapshot())

    def test_refused_operations_write_no_entry(self) -> None:
        ledger = WorkflowCostLedger(D("5"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("6"))
        self.assertEqual(ledger.audit_log, ())

    def test_audit_log_is_read_only_tuple(self) -> None:
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_step_status_reports_each_state(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        self.assertEqual(ledger.step_status("a"), "unreserved")
        ledger.reserve("a", D("1.00"))
        self.assertEqual(ledger.step_status("a"), "reserved")
        ledger.settle("a", D("1.00"))
        self.assertEqual(ledger.step_status("a"), "settled")


if __name__ == "__main__":
    unittest.main()
