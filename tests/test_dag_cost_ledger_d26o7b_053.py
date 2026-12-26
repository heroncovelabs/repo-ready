import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_053 import (
    BalanceSnapshot,
    DagCostLedger,
    DuplicateStepError,
    LedgerError,
    OverBudgetError,
    ReconciliationError,
    UnreservedStepError,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class LedgerTestCase(unittest.TestCase):
    def assertReconciles(self, ledger: DagCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(
            report.holds_total + report.excess,
            report.settled + report.released + report.on_hold,
        )


class TrackingTests(LedgerTestCase):
    def test_reserve_then_settle_below_hold_releases_remainder(self) -> None:
        ledger = DagCostLedger("100.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().reserved, D("10.00"))
        self.assertEqual(ledger.snapshot().available, D("90.00"))
        self.assertReconciles(ledger)

        entry = ledger.settle("a", "6.25")
        self.assertEqual(entry.released, D("3.75"))
        self.assertEqual(entry.excess, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("6.25"))
        self.assertEqual(snap.available, D("93.75"))
        self.assertReconciles(ledger)

    def test_charge_exactly_at_hold(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "20")
        entry = ledger.settle("a", "20")
        self.assertEqual(entry.released, D("0.00"))
        self.assertEqual(entry.excess, D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("30.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        # free budget = 100 - 20 = 80; overage of 5 fits
        entry = ledger.settle("a", "15")
        self.assertEqual(entry.excess, D("5.00"))
        self.assertEqual(entry.released, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("15.00"))
        self.assertEqual(snap.reserved, D("10.00"))
        self.assertEqual(snap.available, D("75.00"))
        self.assertReconciles(ledger)
        report = ledger.reconcile()
        self.assertEqual(report.excess, D("5.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = DagCostLedger("40")
        ledger.reserve("a", "25")
        entry = ledger.release("a")
        self.assertEqual(entry.released, D("25.00"))
        self.assertEqual(ledger.snapshot().available, D("40.00"))
        self.assertReconciles(ledger)

    def test_open_step_is_on_hold_in_reconciliation(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        ledger.settle("a", "12")
        report = ledger.reconcile()
        self.assertEqual(report.on_hold, D("20.00"))
        self.assertEqual(report.holds_total, D("50.00"))
        self.assertEqual(report.settled, D("12.00"))
        self.assertEqual(report.released, D("18.00"))
        self.assertEqual(report.excess, D("0.00"))
        self.assertTrue(report.balanced)

    def test_reconcile_after_every_step_kind(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("below", "10")
        self.assertReconciles(ledger)
        ledger.reserve("exact", "10")
        self.assertReconciles(ledger)
        ledger.reserve("above", "10")
        self.assertReconciles(ledger)
        ledger.reserve("released", "10")
        self.assertReconciles(ledger)
        ledger.reserve("open", "10")
        self.assertReconciles(ledger)

        ledger.settle("below", "4")
        self.assertReconciles(ledger)
        ledger.settle("exact", "10")
        self.assertReconciles(ledger)
        ledger.settle("above", "13")
        self.assertReconciles(ledger)
        ledger.release("released")
        self.assertReconciles(ledger)

        report = ledger.reconcile()
        self.assertEqual(report.holds_total, D("50.00"))
        self.assertEqual(report.excess, D("3.00"))
        self.assertEqual(report.settled, D("27.00"))
        self.assertEqual(report.released, D("16.00"))
        self.assertEqual(report.on_hold, D("10.00"))

    def test_reconciliation_detects_corrupted_state(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger._settled += D("1.00")  # simulate corruption
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


class RoundingTests(LedgerTestCase):
    def test_half_up_rounding_to_cents_on_reserve(self) -> None:
        ledger = DagCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, D("10.01"))
        ledger.reserve("a", "0.005")
        self.assertEqual(ledger.snapshot().reserved, D("0.01"))
        ledger.reserve("b", "0.004")
        self.assertEqual(ledger.snapshot().reserved, D("0.01"))

    def test_partial_refund_is_exact_cents(self) -> None:
        ledger = DagCostLedger("1.00")
        ledger.reserve("a", "0.30")
        entry = ledger.settle("a", "0.10")
        self.assertEqual(entry.released, D("0.20"))
        self.assertEqual(ledger.snapshot().available, D("0.90"))

    def test_thirds_rounded_half_up_on_charge(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "1.00")
        entry = ledger.settle("a", "0.335")  # rounds to 0.34
        self.assertEqual(entry.amount, D("0.34"))
        self.assertEqual(entry.released, D("0.66"))
        self.assertReconciles(ledger)

    def test_float_inputs_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger(100.0)
        ledger = DagCostLedger("100")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", 0.5)

    def test_non_finite_and_malformed_rejected(self) -> None:
        ledger = DagCostLedger("100")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("-1")


class OverBudgetTests(LedgerTestCase):
    def test_reservation_over_cap_refused_without_state_change(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "30")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertReconciles(ledger)

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "50")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "40")
        ledger.settle("a", "40")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "10.01")
        ledger.reserve("b", "10")
        self.assertReconciles(ledger)

    def test_overage_refused_when_free_budget_insufficient(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "85")
        # available = 5; overage 5.01 must be refused
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "15.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.reconcile().excess, D("0.00"))
        self.assertReconciles(ledger)

    def test_overage_exactly_free_budget_accepted(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "85")
        entry = ledger.settle("a", "15")
        self.assertEqual(entry.excess, D("5.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_refused_overage_then_fitting_charge_still_reconciles(self) -> None:
        ledger = DagCostLedger("20")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "25")
        self.assertReconciles(ledger)
        ledger.settle("a", "12")
        self.assertReconciles(ledger)


class ValidationTests(LedgerTestCase):
    def test_negative_reservation_rejected(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))

    def test_negative_charge_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().reserved, D("5.00"))

    def test_zero_charge_releases_full_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        entry = ledger.settle("a", "0")
        self.assertEqual(entry.released, D("5.00"))
        self.assertReconciles(ledger)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, D("10.00"))

    def test_reusing_step_id_after_settlement_rejected(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = DagCostLedger("100")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_invalid_transitions_rejected(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "4")  # double settle
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")  # release after settle
        ledger.reserve("b", "10")
        ledger.release("b")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("b", "1")  # settle after release
        with self.assertRaises(UnreservedStepError):
            ledger.release("b")  # double release
        with self.assertRaises(UnreservedStepError):
            ledger.release("never")
        self.assertReconciles(ledger)

    def test_empty_step_id_rejected(self) -> None:
        ledger = DagCostLedger("100")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("", "1")


class AuditAndSnapshotTests(LedgerTestCase):
    def test_audit_log_is_ordered_and_snapshots_are_deterministic(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "12")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].excess, D("2.00"))
        self.assertEqual(log[3].released, D("20.00"))
        self.assertEqual(
            log[-1].balance,
            BalanceSnapshot(
                cap=D("100.00"),
                reserved=D("0.00"),
                settled=D("12.00"),
                available=D("88.00"),
            ),
        )

    def test_snapshot_dict_is_stable_strings(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_refused_operations_leave_no_audit_entry(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "6")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "20")  # overage 15 > free budget 5
        self.assertEqual(len(ledger.audit_log), 1)

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
