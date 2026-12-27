import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_015 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


D = Decimal


class ReconcileMixin:
    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced)


class TestBalances(ReconcileMixin, unittest.TestCase):
    def test_snapshot_initial(self) -> None:
        ledger = WorkflowCostLedger(D("10.00"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(D("10.00"), D("0.00"), D("0.00"), D("10.00")),
        )

    def test_reserve_reduces_available(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("4.00"))
        self.assertEqual(snap.available, D("6.00"))
        self.assertReconciles(ledger)

    def test_int_amounts_accepted(self) -> None:
        ledger = WorkflowCostLedger(5)
        self.assertEqual(ledger.snapshot().cap, D("5.00"))
        ledger.reserve("a", 2)
        self.assertEqual(ledger.snapshot().available, D("3.00"))


class TestExactCentRounding(ReconcileMixin, unittest.TestCase):
    def test_cap_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger(D("10.005"))
        self.assertEqual(ledger.snapshot().cap, D("10.01"))

    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        self.assertEqual(ledger.reserve("a", D("1.234")), D("1.23"))
        self.assertEqual(ledger.reserve("b", D("1.235")), D("1.24"))
        self.assertEqual(ledger.snapshot().reserved, D("2.47"))
        self.assertReconciles(ledger)

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("2.00"))
        remainder = ledger.settle("a", D("1.005"))
        self.assertEqual(remainder, D("0.99"))
        self.assertEqual(ledger.snapshot().settled, D("1.01"))
        self.assertReconciles(ledger)

    def test_tiny_positive_amount_rounds_to_zero_cents(self) -> None:
        ledger = WorkflowCostLedger(D("1"))
        self.assertEqual(ledger.reserve("a", D("0.004")), D("0.00"))
        self.assertReconciles(ledger)

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)

    def test_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("NaN"))
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("Infinity"))


class TestNegativeAmounts(ReconcileMixin, unittest.TestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("-1"))

    def test_negative_cap_just_below_zero_rejected_before_rounding(self) -> None:
        # -0.004 rounds to -0.00, which is not below zero; the sign must be
        # checked on the raw value.
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("-0.004"))

    def test_negative_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-1"))
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))

    def test_negative_hold_just_below_zero_rejected_before_rounding(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-0.004"))
        self.assertEqual(ledger.audit_log()[-1].action, "init")
        self.assertReconciles(ledger)

    def test_negative_charge_rejected_before_rounding(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("-0.004"))
        # Step remains open and reconciles.
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciles(ledger)

    def test_negative_charge_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("-1"))

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("", D("1"))


class TestOverBudget(ReconcileMixin, unittest.TestCase):
    def test_hold_over_available_refused(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("7"))
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("3.01"))
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertReconciles(ledger)

    def test_hold_exactly_available_allowed(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("7"))
        ledger.reserve("b", D("3"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_overcommit_after_settlement_refused(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("10"))
        ledger.settle("a", D("9"))
        # Only 1.00 is free; the settled 9.00 is not refundable.
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("1.01"))
        ledger.reserve("b", D("1"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_refused_even_with_free_budget(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("2"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("2.01"))
        # Step is still open, budget untouched.
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("2.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("8.00"))
        self.assertReconciles(ledger)
        # The step can still be settled at or below its hold.
        ledger.settle("a", D("2"))
        self.assertReconciles(ledger)

    def test_charge_rounding_down_to_hold_accepted(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("2.00"))
        # 2.004 rounds to 2.00, which equals the hold: accepted, not excess.
        self.assertEqual(ledger.settle("a", D("2.004")), D("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_by_cent_refused(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("2.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("2.01"))
        self.assertReconciles(ledger)


class TestSettlementRefunds(ReconcileMixin, unittest.TestCase):
    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("5"))
        self.assertEqual(ledger.settle("a", D("3.25")), D("1.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("0.00"), D("3.25"), D("6.75")))
        self.assertReconciles(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("5"))
        self.assertEqual(ledger.settle("a", D("5")), D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("5.00"))
        self.assertEqual(snap.available, D("5.00"))
        self.assertReconciles(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("5"))
        self.assertEqual(ledger.settle("a", D("0")), D("5.00"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))
        self.assertReconciles(ledger)

    def test_zero_charge_writes_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("5"))
        ledger.settle("a", D("5"))
        actions = [e.action for e in ledger.audit_log()]
        self.assertEqual(actions, ["init", "reserve", "settle"])

    def test_released_capacity_is_reusable(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("8"))
        ledger.settle("a", D("1"))
        ledger.reserve("b", D("7"))
        self.assertEqual(ledger.snapshot().available, D("2.00"))
        self.assertReconciles(ledger)


class TestRelease(ReconcileMixin, unittest.TestCase):
    def test_release_open_hold_in_full(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        self.assertEqual(ledger.release("a"), D("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("10.00"))
        self.assertReconciles(ledger)

    def test_release_twice_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("1"))
        self.assertReconciles(ledger)

    def test_release_after_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.settle("a", D("1"))
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_release_unreserved_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.release("ghost")


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("1"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciles(ledger)

    def test_duplicate_reservation_after_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("1"))
        ledger.settle("a", D("1"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("1"))
        self.assertReconciles(ledger)

    def test_settle_unreserved_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", D("1"))
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertReconciles(ledger)

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.settle("a", D("1"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("1"))
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertReconciles(ledger)

    def test_empty_step_id_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.settle("", D("0"))


class TestReconciliationEveryStep(ReconcileMixin, unittest.TestCase):
    def test_reconciles_after_each_kind_of_step(self) -> None:
        ledger = WorkflowCostLedger(D("20"))
        ledger.reserve("below", D("5"))
        self.assertReconciles(ledger)
        ledger.reserve("exact", D("4"))
        self.assertReconciles(ledger)
        ledger.reserve("over", D("3"))
        self.assertReconciles(ledger)
        ledger.reserve("released", D("2"))
        self.assertReconciles(ledger)
        ledger.reserve("open", D("1"))
        self.assertReconciles(ledger)

        ledger.settle("below", D("3"))
        self.assertReconciles(ledger)
        ledger.settle("exact", D("4"))
        self.assertReconciles(ledger)
        with self.assertRaises(LedgerError):
            ledger.settle("over", D("3.01"))
        self.assertReconciles(ledger)
        ledger.release("released")
        self.assertReconciles(ledger)
        # "open" stays open.

        report = ledger.reconcile()
        self.assertEqual(report.total_holds, D("15.00"))
        self.assertEqual(report.settled, D("7.00"))
        self.assertEqual(report.released, D("4.00"))
        self.assertEqual(report.still_open, D("4.00"))
        self.assertTrue(report.balanced)

    def test_reconcile_detects_inconsistent_totals(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        # Corrupt the running total behind the ledger's back.
        ledger._reserved = D("9.00")
        with self.assertRaises(LedgerError):
            ledger.reconcile()


class TestAuditAndSnapshots(ReconcileMixin, unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("5"))
        ledger.reserve("b", D("3"))
        ledger.settle("a", D("2"))
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5, 6])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("init", None, None),
                ("reserve", "a", D("5.00")),
                ("reserve", "b", D("3.00")),
                ("settle", "a", D("2.00")),
                ("release", "a", D("3.00")),
                ("release", "b", D("3.00")),
            ],
        )

    def test_refused_operations_not_logged(self) -> None:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("5"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("1"))
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("99"))
        self.assertEqual(len(ledger.audit_log()), 2)

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list:
            ledger = WorkflowCostLedger(D("10.00"))
            ledger.reserve("a", D("3.333"))
            ledger.reserve("b", D("2.5"))
            ledger.settle("a", D("1.111"))
            return [ledger.snapshot(), ledger.audit_log()]

        self.assertEqual(run(), run())


class TestCapBoundary(ReconcileMixin, unittest.TestCase):
    def test_zero_cap_allowed_but_refuses_holds(self) -> None:
        ledger = WorkflowCostLedger(D("0"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("0.01"))
        self.assertReconciles(ledger)


if __name__ == "__main__":
    unittest.main()
