import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_165 import (
    CostLedger,
    DuplicateReservation,
    InsufficientBudget,
    InvalidTransition,
    LedgerError,
    quantize_cents,
)

D = Decimal


class ReconcileTestCase(unittest.TestCase):
    def assertReconciled(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds {rec.holds} + excess {rec.excess} != settled {rec.settled}"
            f" + released {rec.released} + on hold {rec.still_on_hold}",
        )


class TestCentRounding(ReconcileTestCase):
    def test_half_up_rounding_to_cents(self) -> None:
        self.assertEqual(quantize_cents("1.005"), D("1.01"))
        self.assertEqual(quantize_cents("1.004"), D("1.00"))
        self.assertEqual(quantize_cents("2.675"), D("2.68"))

    def test_int_and_decimal_inputs_are_exact(self) -> None:
        self.assertEqual(quantize_cents(3), D("3.00"))
        self.assertEqual(quantize_cents(D("0.1") + D("0.2")), D("0.30"))

    def test_rounding_applies_to_holds_and_charges(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "0.005")  # rounds to 0.01
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.01"))
        ledger.settle("a", "0.004")  # rounds to 0.00, releases 0.01
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("10.00"))
        self.assertEqual(ledger.step("a").released, D("0.01"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            CostLedger(10.0)
        ledger = CostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))

    def test_non_finite_and_unparseable_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "Infinity")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "abc")


class TestNegativeAmounts(ReconcileTestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1.00")

    def test_negative_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertIsNone(ledger.step("a"))

    def test_tiny_negative_is_not_zeroed_by_rounding(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.001")

    def test_negative_charge_rejected_and_hold_stays_open(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.step("a").state, "reserved")
        self.assertReconciled(ledger)


class TestOverBudgetRefusal(ReconcileTestCase):
    def test_reservation_over_cap_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(InsufficientBudget):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step("b"))
        self.assertEqual(ledger.snapshot().reserved, D("6.00"))

    def test_reservation_exactly_at_cap_accepted(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciled(ledger)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(InsufficientBudget):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5.00")
        self.assertReconciled(ledger)

    def test_excess_refused_when_free_budget_insufficient(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")  # free budget now 2.00
        with self.assertRaises(InsufficientBudget):
            ledger.settle("a", "6.01")  # excess 2.01 > free 2.00
        self.assertEqual(ledger.step("a").state, "reserved")
        self.assertReconciled(ledger)

    def test_settle_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")  # free budget 2.00
        ledger.settle("a", "6.00")  # excess exactly 2.00 == free budget
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("6.00"))
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciled(ledger)


class TestPartialRefundsOnSettlement(ReconcileTestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "3.25")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("3.25"))
        self.assertEqual(snap.available, D("6.75"))
        self.assertEqual(ledger.step("a").released, D("1.75"))
        self.assertReconciled(ledger)

    def test_zero_charge_fully_releases_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().available, D("10.00"))
        self.assertEqual(ledger.step("a").released, D("5.00"))
        self.assertReconciled(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        self.assertEqual(ledger.step("a").released, D("0.00"))
        self.assertEqual(ledger.snapshot().settled, D("5.00"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_counts_excess_in_reconciliation(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "4.50")  # excess 1.50 drawn from free budget
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("4.50"))
        self.assertEqual(snap.available, D("5.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, D("1.50"))
        self.assertEqual(rec.released, D("0.00"))
        self.assertReconciled(ledger)


class TestReconciliationAcrossSteps(ReconcileTestCase):
    def test_reconciles_after_every_kind_of_step(self) -> None:
        ledger = CostLedger("100.00")
        self.assertReconciled(ledger)

        ledger.reserve("below", "10.00")
        self.assertReconciled(ledger)  # still open
        ledger.settle("below", "7.00")  # charged below hold
        self.assertReconciled(ledger)

        ledger.reserve("exact", "20.00")
        ledger.settle("exact", "20.00")  # charged exactly at hold
        self.assertReconciled(ledger)

        ledger.reserve("above", "15.00")
        ledger.settle("above", "18.25")  # charged above hold, free budget covers
        self.assertReconciled(ledger)

        ledger.reserve("released", "30.00")
        ledger.settle("released", "0.00")  # fully released
        self.assertReconciled(ledger)

        ledger.reserve("open", "5.00")  # never settled
        self.assertReconciled(ledger)

        rec = ledger.reconcile()
        self.assertEqual(rec.holds, D("80.00"))
        self.assertEqual(rec.excess, D("3.25"))
        self.assertEqual(rec.settled, D("45.25"))
        self.assertEqual(rec.released, D("33.00"))
        self.assertEqual(rec.still_on_hold, D("5.00"))
        self.assertEqual(ledger.snapshot().available, D("100.00") - D("45.25") - D("5.00"))

    def test_reconciliation_detects_imbalance(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger._total_holds += D("0.01")  # simulate corruption
        self.assertFalse(ledger.reconcile().balanced)


class TestInvalidTransitions(ReconcileTestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservation):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_duplicate_reservation_after_settlement_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservation):
            ledger.reserve("a", "1.00")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(InvalidTransition):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log[-1].action, "cap")

    def test_double_settlement_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransition):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertReconciled(ledger)

    def test_empty_step_id_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("", "1.00")

    def test_all_refusals_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(InsufficientBudget, LedgerError))
        self.assertTrue(issubclass(DuplicateReservation, LedgerError))
        self.assertTrue(issubclass(InvalidTransition, LedgerError))


class TestSnapshotsAndAudit(ReconcileTestCase):
    def test_snapshot_fields_and_string_form(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "1.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "1.50", "available": "8.50"},
        )

    def test_audit_log_is_ordered_and_sequenced(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")
        ledger.settle("a", "3")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["cap", "reserve", "reserve", "settle"])
        self.assertEqual([e.step_id for e in log], [None, "a", "b", "a"])
        self.assertEqual(log[-1].snapshot.available, D("5.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        before = len(ledger.audit_log)
        with self.assertRaises(DuplicateReservation):
            ledger.reserve("a", "1")
        with self.assertRaises(InsufficientBudget):
            ledger.reserve("b", "100")
        self.assertEqual(len(ledger.audit_log), before)

    def test_identical_sequences_give_identical_snapshots_and_logs(self) -> None:
        def run() -> tuple:
            ledger = CostLedger("50.00")
            ledger.reserve("x", "12.345")
            ledger.reserve("y", "7.10")
            ledger.settle("x", "9.99")
            ledger.settle("y", "8.00")
            return (
                [e.snapshot.as_dict() for e in ledger.audit_log],
                [(e.seq, e.action, e.step_id, str(e.amount)) for e in ledger.audit_log],
            )

        self.assertEqual(run(), run())

    def test_audit_log_is_a_copy(self) -> None:
        ledger = CostLedger("10")
        ledger.audit_log.clear()
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
