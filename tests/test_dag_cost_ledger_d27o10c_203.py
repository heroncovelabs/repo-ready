import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_203 import (
    AuditAction,
    BalanceSnapshot,
    LedgerError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
)

D = Decimal


class ReconcileMixin:
    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(
            report.holds + report.excess,
            report.settled + report.released + report.reserved,
        )


class TestSnapshotsAndTypes(ReconcileMixin, unittest.TestCase):
    def test_c1_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.reserve("b", "3.00")
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("7.00"), D("0.00"), D("3.00")))
        snap = ledger.settle("a", "2.50")
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("3.00"), D("2.50"), D("4.50")))
        snap = ledger.release("b")
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("0.00"), D("2.50"), D("7.50")))
        self.assertReconciles(ledger)

    def test_c1_amounts_are_decimal_and_floats_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        self.assertIsInstance(ledger.snapshot().available, Decimal)

    def test_c1_int_and_str_inputs_are_exact(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", "0.10")
        ledger.reserve("b", 1)
        self.assertEqual(ledger.snapshot().reserved, D("1.10"))
        self.assertEqual(ledger.snapshot().available, D("3.90"))


class TestExactCentRounding(ReconcileMixin, unittest.TestCase):
    def test_c4_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.snapshot().reserved, D("1.01"))

    def test_c4_half_cent_charge_rounds_up(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.125")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("1.13"))
        self.assertEqual(snap.available, D("8.87"))
        self.assertEqual(ledger.audit_log[-1].released, D("0.87"))
        self.assertReconciles(ledger)

    def test_c4_thirds_do_not_drift(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.333")
        ledger.settle("a", "0.333")
        self.assertEqual(ledger.snapshot().settled, D("0.33"))
        self.assertEqual(ledger.snapshot().available, D("0.67"))
        self.assertReconciles(ledger)

    def test_c1_snapshot_values_are_cent_quantized(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.2")
        self.assertEqual(str(ledger.snapshot().reserved), "1.20")
        self.assertEqual(str(ledger.snapshot().cap), "3.00")

    def test_c4_negative_cap_minus_0004_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-0.004")

    def test_c4_negative_cap_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_c4_zero_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("0")
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_c4_negative_hold_minus_0004_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_c4_negative_charge_minus_0004_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertReconciles(ledger)

    def test_c4_positive_sub_cent_amount_rounds_to_zero_not_negative(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "0.004")
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertReconciles(ledger)

    def test_c2_negative_amount_refused_for_reserve(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-1.00"))

    def test_c2_non_finite_amount_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "Infinity")

    def test_c2_unparseable_amount_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "twelve")


class TestPartialRefundsOnSettlement(ReconcileMixin, unittest.TestCase):
    def test_c4_partial_refund_returns_remainder_to_available(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "3.20")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("3.20"))
        self.assertEqual(snap.available, D("6.80"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.released, D("1.80"))
        self.assertEqual(entry.excess, D("0.00"))
        self.assertReconciles(ledger)

    def test_c4_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.available, D("10.00"))
        self.assertEqual(ledger.audit_log[-1].released, D("5.00"))
        self.assertReconciles(ledger)

    def test_c4_charge_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        self.assertEqual(ledger.audit_log[-1].released, D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("5.00"))
        self.assertReconciles(ledger)

    def test_c4_charge_below_hold_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "1.00")
        report = ledger.reconcile()
        self.assertEqual(report.holds, D("4.00"))
        self.assertEqual(report.excess, D("0.00"))
        self.assertEqual(report.settled, D("1.00"))
        self.assertEqual(report.released, D("3.00"))
        self.assertEqual(report.reserved, D("0.00"))

    def test_c4_charge_above_hold_within_free_budget_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")  # free budget: 4.00
        snap = ledger.settle("a", "5.50")  # excess 1.50 covered by free budget
        self.assertEqual(snap.settled, D("5.50"))
        self.assertEqual(snap.reserved, D("2.00"))
        self.assertEqual(snap.available, D("2.50"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.excess, D("1.50"))
        self.assertEqual(entry.released, D("0.00"))
        report = ledger.reconcile()
        self.assertEqual(report.excess, D("1.50"))
        self.assertEqual(report.holds + report.excess, D("7.50"))
        self.assertEqual(report.settled + report.released + report.reserved, D("7.50"))

    def test_c4_charge_exactly_at_free_budget_accepted(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")  # free: 2.00
        snap = ledger.settle("a", "6.00")
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciles(ledger)

    def test_c4_charge_above_hold_and_open_step_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "3.50")  # excess 0.50, free 4.00
        self.assertReconciles(ledger)
        ledger.release("b")
        self.assertReconciles(ledger)


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_c2_reserve_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertIsNone(
            next((e for e in ledger.audit_log if e.step_id == "b"), None)
        )
        self.assertReconciles(ledger)

    def test_c2_reserve_exactly_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_c2_reserve_counts_settled_spend(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertReconciles(ledger)

    def test_c2_charge_above_hold_beyond_free_budget_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")  # free: 2.00
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "6.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertReconciles(ledger)

    def test_c2_charge_above_hold_refused_with_zero_free_budget(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")
        self.assertReconciles(ledger)

    def test_c2_over_budget_is_a_ledger_error(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_c2_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciles(ledger)

    def test_c2_duplicate_reservation_refused_after_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.50")

    def test_c2_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_c2_settle_twice_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertReconciles(ledger)

    def test_c2_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertReconciles(ledger)

    def test_c2_release_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_c2_release_twice_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertEqual(ledger.snapshot().available, D("10.00"))

    def test_c2_release_settled_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_c2_empty_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1.00")

    def test_c2_failed_operations_leave_no_audit_entries(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        for call in (
            lambda: ledger.reserve("a", "1.00"),
            lambda: ledger.settle("nope", "1.00"),
            lambda: ledger.release("nope"),
            lambda: ledger.reserve("b", "-0.004"),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(len(ledger.audit_log), 1)


class TestAuditLogAndDeterminism(ReconcileMixin, unittest.TestCase):
    def test_c3_audit_log_is_ordered_and_complete(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [
                (AuditAction.RESERVE, "a"),
                (AuditAction.RESERVE, "b"),
                (AuditAction.SETTLE, "a"),
                (AuditAction.RELEASE, "b"),
            ],
        )
        self.assertEqual(log[2].amount, D("1.25"))
        self.assertEqual(log[2].released, D("1.75"))
        self.assertEqual(log[3].released, D("2.00"))

    def test_c3_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_c3_snapshots_are_deterministic(self) -> None:
        def run() -> list[BalanceSnapshot]:
            ledger = WorkflowCostLedger("10.00")
            out = [ledger.reserve("a", "1.10")]
            out.append(ledger.reserve("b", "2.20"))
            out.append(ledger.settle("a", "0.99"))
            out.append(ledger.release("b"))
            return out

        self.assertEqual(run(), run())

    def test_c3_snapshot_is_frozen(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        snap = ledger.snapshot()
        with self.assertRaises(AttributeError):
            snap.cap = D("1")  # type: ignore[misc]

    def test_c3_reconcile_detects_inconsistent_state(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger._steps["a"].released = D("1.00")  # corrupt the record
        with self.assertRaises(LedgerError):
            ledger.reconcile()


if __name__ == "__main__":
    unittest.main()
