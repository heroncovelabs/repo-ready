import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_230 import (
    BalanceSnapshot,
    BudgetExceededError,
    DagCostLedger,
    InvalidTransitionError,
    LedgerError,
    ReconciliationError,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class ReconcileMixin:
    """Every step is followed by a reconciliation check."""

    def assertReconciles(self, ledger: DagCostLedger) -> None:
        ledger.reconcile()  # raises ReconciliationError on mismatch
        snap = ledger.snapshot()
        self.assertEqual(snap.available, snap.cap - snap.settled - snap.reserved)


class TestTracking(ReconcileMixin, unittest.TestCase):
    def test_cap_hold_settle_and_release_are_tracked(self) -> None:
        ledger = DagCostLedger("100.00")
        ledger.reserve("a", "40.00")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot(), BalanceSnapshot(D("100.00"), D("40.00"), D("0.00"), D("60.00")))
        ledger.settle("a", "30.00")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().settled, D("30.00"))
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("70.00"))
        ledger.reserve("b", "20.00")
        ledger.release("b")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().available, D("70.00"))
        self.assertEqual(ledger.reconcile()["released"], "30.00")  # 10 refund + 20 release

    def test_release_counts_full_hold_as_released(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "12.34")
        ledger.release("a")
        self.assertEqual(ledger.reconcile()["released"], "12.34")
        self.assertEqual(ledger.reconcile()["reserved"], "0.00")
        self.assertReconciles(ledger)

    def test_reconcile_detects_tampered_totals(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        ledger._reserved_total = D("0.00")  # simulate corruption
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


class TestSettlementRounding(ReconcileMixin, unittest.TestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "3.25")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile()["released"], "6.75")
        self.assertEqual(ledger.snapshot().available, D("96.75"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.refund, D("6.75"))
        self.assertEqual(entry.excess, D("0.00"))

    def test_charge_exactly_at_hold(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "10.00")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile()["released"], "0.00")
        self.assertEqual(ledger.reconcile()["excess"], "0.00")

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "50.00")
        ledger.settle("a", "25.00")  # excess 15.00, free budget 40.00
        self.assertReconciles(ledger)
        totals = ledger.reconcile()
        self.assertEqual(totals["excess"], "15.00")
        self.assertEqual(totals["settled"], "25.00")
        self.assertEqual(ledger.snapshot().available, D("25.00"))
        self.assertEqual(ledger.audit_log[-1].excess, D("15.00"))

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "85.00")  # available now 5.00
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "16.00")  # excess 6.00 > free 5.00
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertReconciles(ledger)
        ledger.settle("a", "15.00")  # excess exactly 5.00 is allowed
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_half_cent_rounds_up(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.snapshot().reserved, D("1.01"))
        ledger.settle("a", "0.005")
        self.assertEqual(ledger.snapshot().settled, D("0.01"))
        self.assertReconciles(ledger)

    def test_sub_half_cent_rounds_down(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.004")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciles(ledger)

    def test_negative_fraction_below_cent_is_refused_as_cap(self) -> None:
        with self.assertRaises(ValueError):
            DagCostLedger("-0.004")

    def test_negative_fraction_below_cent_is_refused_as_hold(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.004")
        self.assertIsNone(ledger.step_state("a"))
        self.assertReconciles(ledger)

    def test_negative_fraction_below_cent_is_refused_as_charge(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertReconciles(ledger)

    def test_zero_fraction_is_accepted(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "0.004")
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertReconciles(ledger)

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DagCostLedger(10.0)
        ledger = DagCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)

    def test_non_finite_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DagCostLedger("NaN")
        with self.assertRaises(ValueError):
            DagCostLedger("Infinity")

    def test_int_and_str_inputs_are_exact(self) -> None:
        ledger = DagCostLedger(7)
        ledger.reserve("a", "0.10")
        ledger.reserve("b", 2)
        self.assertEqual(ledger.snapshot().reserved, D("2.10"))
        self.assertEqual(ledger.snapshot().available, D("4.90"))


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertReconciles(ledger)
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "9.00")
        ledger.settle("a", "9.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.01")
        self.assertReconciles(ledger)

    def test_negative_cap_refused(self) -> None:
        with self.assertRaises(ValueError):
            DagCostLedger("-1.00")

    def test_negative_hold_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")

    def test_negative_charge_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")
        self.assertReconciles(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertReconciles(ledger)

    def test_duplicate_reservation_after_settlement_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertReconciles(ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertReconciles(ledger)

    def test_settle_twice_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertReconciles(ledger)

    def test_settle_after_release_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertReconciles(ledger)

    def test_release_unreserved_or_twice_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_empty_step_id_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("", "1")
        with self.assertRaises(ValueError):
            ledger.reserve("   ", "1")

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestSnapshotsAndAudit(ReconcileMixin, unittest.TestCase):
    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict:
            ledger = DagCostLedger("20")
            ledger.reserve("a", "5.555")
            ledger.settle("a", "2.00")
            ledger.reserve("b", "3")
            return ledger.snapshot().as_dict()

        self.assertEqual(run(), run())
        self.assertEqual(run(), {"cap": "20.00", "reserved": "3.00", "settled": "2.00", "available": "15.00"})

    def test_audit_log_is_ordered_and_sequenced(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        ledger.settle("a", "4")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")])
        self.assertEqual(log[2].refund, D("6.00"))
        self.assertEqual(log[3].refund, D("10.00"))
        self.assertReconciles(ledger)

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = DagCostLedger("5")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "6")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = DagCostLedger("5")
        ledger.reserve("a", "1")
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
