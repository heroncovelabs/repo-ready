import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_105 import (
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)

D = Decimal


class ReconcileMixin:
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds+excess={rec.holds + rec.excess} "
            f"settled+released+open={rec.settled + rec.released + rec.open}",
        )


class TestCentRounding(unittest.TestCase):
    def test_half_up_rounds_to_cent(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("0.015"), D("0.02"))
        self.assertEqual(to_cents("2.345"), D("2.35"))

    def test_below_half_cent_rounds_down(self) -> None:
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents("1.994"), D("1.99"))

    def test_int_and_decimal_inputs_quantized(self) -> None:
        self.assertEqual(to_cents(3), D("3.00"))
        self.assertEqual(to_cents(D("1.1")), D("1.10"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(0.1)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)

    def test_non_finite_and_garbage_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("NaN")
        with self.assertRaises(LedgerError):
            to_cents("Infinity")
        with self.assertRaises(LedgerError):
            to_cents("abc")
        with self.assertRaises(LedgerError):
            to_cents(True)

    def test_reserve_rounds_amount_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.005")
        self.assertEqual(ledger.snapshot().reserved, D("0.01"))

    def test_settle_rounds_charge_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.994")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("0.99"))
        self.assertEqual(snap.released, D("0.01"))
        self.assertEqual(snap.available, D("9.01"))


class TestBalancesAndSettlement(ReconcileMixin, unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("5")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("5.00"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("5.00"))
        self.assertBalanced(ledger)

    def test_charge_below_hold_partially_refunds(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        self.assertBalanced(ledger)
        entry = ledger.settle("a", "2.50")
        self.assertEqual(entry.released, D("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("2.50"))
        self.assertEqual(snap.released, D("1.50"))
        self.assertEqual(snap.available, D("7.50"))
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        self.assertBalanced(ledger)
        entry = ledger.settle("a", "3.00")
        self.assertEqual(entry.released, D("0.00"))
        self.assertEqual(entry.excess, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("3.00"))
        self.assertEqual(snap.available, D("7.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        self.assertBalanced(ledger)
        # free budget before settling a = 10 - 5 = 5, excess = 1.50 fits
        entry = ledger.settle("a", "4.50")
        self.assertEqual(entry.excess, D("1.50"))
        self.assertEqual(entry.released, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("2.00"))
        self.assertEqual(snap.settled, D("4.50"))
        self.assertEqual(snap.excess, D("1.50"))
        self.assertEqual(snap.available, D("3.50"))
        self.assertBalanced(ledger)
        ledger.settle("b", "0.00")
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_excess_exceeds_free_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "6.00")
        # free before settling a = 1.00; excess 1.01 does not fit
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "4.01")
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertEqual(ledger.snapshot().excess, D("0.00"))
        self.assertBalanced(ledger)
        # the step is still open and can be settled within budget
        ledger.settle("a", "4.00")
        self.assertBalanced(ledger)

    def test_charge_above_hold_exactly_free_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "6.00")
        entry = ledger.settle("a", "4.00")  # excess 1.00 == free budget
        self.assertEqual(entry.excess, D("1.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_release_returns_hold_and_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "1.00")
        self.assertBalanced(ledger)
        entry = ledger.release("a")
        self.assertEqual(entry.released, D("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("1.00"))
        self.assertEqual(snap.released, D("4.00"))
        self.assertEqual(snap.available, D("9.00"))
        self.assertBalanced(ledger)

    def test_still_open_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        rec = ledger.reconcile()
        self.assertEqual(rec.open, D("2.00"))
        self.assertEqual(rec.holds, D("2.00"))
        self.assertTrue(rec.balanced)

    def test_mixed_steps_reconcile_after_every_step(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("below", "5.00")
        self.assertBalanced(ledger)
        ledger.reserve("exact", "4.00")
        self.assertBalanced(ledger)
        ledger.reserve("above", "3.00")
        self.assertBalanced(ledger)
        ledger.reserve("cancel", "2.00")
        self.assertBalanced(ledger)
        ledger.settle("below", "1.00")
        self.assertBalanced(ledger)
        ledger.settle("exact", "4.00")
        self.assertBalanced(ledger)
        ledger.settle("above", "3.50")
        self.assertBalanced(ledger)
        ledger.release("cancel")
        self.assertBalanced(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds + rec.excess, D("14.50"))
        self.assertEqual(rec.settled, D("8.50"))
        self.assertEqual(rec.released, D("6.00"))
        self.assertEqual(rec.open, D("0.00"))

    def test_zero_hold_and_zero_charge(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("z", "0")
        self.assertBalanced(ledger)
        ledger.settle("z", "0")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.snapshot().settled, D("0.00"))


class TestOverBudget(ReconcileMixin, unittest.TestCase):
    def test_reserve_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertBalanced(ledger)

    def test_reserve_exactly_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6.00")
        ledger.settle("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4.00")
        self.assertBalanced(ledger)

    def test_over_budget_is_ledger_error(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_negative_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")
        self.assertBalanced(ledger)

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertBalanced(ledger)

    def test_duplicate_reservation_rejected_after_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.50")
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertBalanced(ledger)

    def test_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertBalanced(ledger)

    def test_release_unreserved_or_settled_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_release_twice_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")


class TestAuditAndSnapshots(unittest.TestCase):
    def test_audit_log_ordered_with_actions(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "2.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].released, D("1.00"))
        self.assertEqual(log[3].released, D("2.00"))

    def test_audit_entry_snapshots_are_per_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.00")
        log = ledger.audit_log
        self.assertEqual(log[0].snapshot.reserved, D("3.00"))
        self.assertEqual(log[0].snapshot.available, D("7.00"))
        self.assertEqual(log[1].snapshot.reserved, D("0.00"))
        self.assertEqual(log[1].snapshot.settled, D("1.00"))
        self.assertEqual(log[1].snapshot.available, D("9.00"))

    def test_snapshot_dict_is_deterministic_strings(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.5")
        d = ledger.snapshot().as_dict()
        self.assertEqual(d["cap"], "10.00")
        self.assertEqual(d["reserved"], "1.50")
        self.assertEqual(d["settled"], "0.00")
        self.assertEqual(d["available"], "8.50")

    def test_refused_operations_leave_no_audit_entry(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "4.00")
        before = ledger.audit_log
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.10")
        self.assertEqual(ledger.audit_log, before)

    def test_open_steps_listing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("b", "1.00")
        self.assertEqual(ledger.open_steps(), ("a",))


if __name__ == "__main__":
    unittest.main()
