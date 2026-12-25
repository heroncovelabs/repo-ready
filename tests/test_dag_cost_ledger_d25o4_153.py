import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_153 import (
    BalanceSnapshot,
    DagCostLedgerError,
    WorkflowCostLedger,
    to_cents,
)


class LedgerTestCase(unittest.TestCase):
    def ledger(self, cap: str = "100.00") -> WorkflowCostLedger:
        return WorkflowCostLedger("wf-1", cap)

    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        self.assertTrue(ledger.reconcile().balanced)


class DecimalRoundingTests(LedgerTestCase):
    def test_half_cent_rounds_up(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))

    def test_below_half_cent_rounds_down_to_zero(self) -> None:
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))

    def test_integers_and_decimals_are_exact(self) -> None:
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.10")), Decimal("0.10"))

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(0.1)

    def test_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(True)

    def test_rounding_applies_to_the_cap(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.005")
        self.assertEqual(ledger.cap, Decimal("10.01"))

    def test_cent_rounding_keeps_reconciliation_exact(self) -> None:
        ledger = self.ledger("1.00")
        ledger.reserve("a", "0.333")  # rounds to 0.33
        ledger.settle("a", "0.335")  # rounds to 0.34, excess 0.01
        ledger.reserve("b", "0.66")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)


class NegativeAmountTests(LedgerTestCase):
    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(DagCostLedgerError):
            WorkflowCostLedger("wf", "-1.00")

    def test_negative_reserve_is_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "-1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_tiny_negative_is_rejected_not_rounded_to_zero(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "-0.001")

    def test_negative_settle_is_rejected_and_hold_stays_open(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "5.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "-0.50")
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertReconciles(ledger)

    def test_non_numeric_string_is_rejected(self) -> None:
        with self.assertRaises(DagCostLedgerError):
            to_cents("abc")

    def test_non_finite_is_rejected(self) -> None:
        with self.assertRaises(DagCostLedgerError):
            to_cents("NaN")
        with self.assertRaises(DagCostLedgerError):
            to_cents("Infinity")

    def test_blank_step_id_is_rejected(self) -> None:
        with self.assertRaises(DagCostLedgerError):
            self.ledger().reserve("  ", "1.00")


class OverCommitTests(LedgerTestCase):
    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = self.ledger("10.00")
        snap = ledger.reserve("a", "10.00")
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_reserve_over_cap_is_refused(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertReconciles(ledger)

    def test_reserve_counts_settled_spend(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_over_budget_charge_is_refused_when_free_budget_is_short(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # free budget now 1.00
        before = ledger.snapshot()
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertEqual(len(ledger.audit_log), 2)
        self.assertReconciles(ledger)

    def test_over_budget_refusal_then_fitting_charge_succeeds(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "5.01")
        ledger.settle("a", "5.00")  # excess exactly 1.00 == free budget
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)


class SettlementTests(LedgerTestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "2.50")
        self.assertEqual(snap, BalanceSnapshot(
            cap=Decimal("10.00"),
            reserved=Decimal("0.00"),
            settled=Decimal("2.50"),
            available=Decimal("7.50"),
        ))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.released, Decimal("1.50"))
        self.assertEqual(entry.excess, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "4.00")
        self.assertEqual(snap.settled, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("6.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_is_accepted_when_free_budget_covers_it(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "6.00")  # excess 2.00, free budget 6.00
        self.assertEqual(snap.settled, Decimal("6.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("4.00"))
        self.assertEqual(ledger.audit_log[-1].excess, Decimal("2.00"))
        self.assertReconciles(ledger)

    def test_settle_unreserved_step_is_refused(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())
        self.assertReconciles(ledger)

    def test_settle_twice_is_refused(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "4.00")
        ledger.settle("a", "3.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("3.00"))
        self.assertReconciles(ledger)


class ReleaseTests(LedgerTestCase):
    def test_release_returns_full_hold(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), "released")
        self.assertReconciles(ledger)

    def test_release_unreserved_is_refused(self) -> None:
        with self.assertRaises(DagCostLedgerError):
            self.ledger().release("ghost")

    def test_release_after_settle_is_refused(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_settle_after_release_is_refused(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "4.00")
        ledger.release("a")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "1.00")
        self.assertReconciles(ledger)


class InvalidTransitionTests(LedgerTestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertReconciles(ledger)

    def test_reserve_again_after_settle_is_refused(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "1.00")
        self.assertReconciles(ledger)

    def test_reserve_again_after_release_is_refused(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "1.00")
        self.assertReconciles(ledger)


class SnapshotAndAuditTests(LedgerTestCase):
    def test_snapshot_dict_is_deterministic_strings(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_sequenced(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "5.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log], [
            ("reserve", "a"),
            ("reserve", "b"),
            ("settle", "a"),
            ("release", "b"),
        ])
        self.assertEqual(log[2].excess, Decimal("1.00"))
        self.assertEqual(log[3].released, Decimal("3.00"))
        self.assertEqual(log[3].available_after, Decimal("5.00"))
        self.assertReconciles(ledger)

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = self.ledger("1.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log, ())

    def test_identical_sequences_produce_identical_output(self) -> None:
        def run() -> tuple:
            ledger = self.ledger("10.00")
            ledger.reserve("a", "3.333")
            ledger.settle("a", "3.335")
            return ledger.snapshot().to_dict(), ledger.audit_log, ledger.reconcile()

        self.assertEqual(run(), run())


class ReconciliationTests(LedgerTestCase):
    def test_empty_ledger_reconciles(self) -> None:
        ledger = self.ledger()
        result = ledger.reconcile()
        self.assertEqual(result.holds, Decimal("0.00"))
        self.assertTrue(result.balanced)

    def test_reconcile_after_each_step_kind(self) -> None:
        ledger = self.ledger("20.00")

        ledger.reserve("below", "5.00")
        self.assertEqual(ledger.reconcile().on_hold, Decimal("5.00"))
        self.assertReconciles(ledger)

        ledger.settle("below", "3.00")  # charged below hold
        self.assertReconciles(ledger)

        ledger.reserve("exact", "4.00")
        self.assertReconciles(ledger)
        ledger.settle("exact", "4.00")  # charged exactly at hold
        self.assertReconciles(ledger)

        ledger.reserve("above", "2.00")
        self.assertReconciles(ledger)
        ledger.settle("above", "3.50")  # charged above hold, excess 1.50
        result = ledger.reconcile()
        self.assertEqual(result.excess, Decimal("1.50"))
        self.assertEqual(result.holds, Decimal("11.00"))
        self.assertEqual(result.settled, Decimal("10.50"))
        self.assertEqual(result.released, Decimal("2.00"))
        self.assertEqual(result.on_hold, Decimal("0.00"))
        self.assertTrue(result.balanced)

        ledger.reserve("released", "6.00")
        self.assertReconciles(ledger)
        ledger.release("released")  # released in full
        self.assertReconciles(ledger)

        ledger.reserve("open", "1.00")  # still open at the end
        result = ledger.reconcile()
        self.assertEqual(result.on_hold, Decimal("1.00"))
        self.assertTrue(result.balanced)

    def test_partial_refund_and_excess_in_same_ledger(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "1.25")  # refund 3.75
        ledger.reserve("b", "2.00")
        ledger.settle("b", "2.75")  # excess 0.75
        result = ledger.reconcile()
        self.assertEqual(result.holds + result.excess, Decimal("7.75"))
        self.assertEqual(result.settled + result.released + result.on_hold, Decimal("7.75"))
        self.assertTrue(result.balanced)
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))


if __name__ == "__main__":
    unittest.main()
