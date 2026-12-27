import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_115 import (
    BudgetExceededError,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    ReconciliationError,
    StepState,
    UnknownStepError,
    WorkflowCostLedger,
)

D = Decimal


class LedgerTestCase(unittest.TestCase):
    def ledger(self, cap="100.00") -> WorkflowCostLedger:
        return WorkflowCostLedger(cap)

    def assertReconciles(self, ledger: WorkflowCostLedger) -> dict:
        return ledger.reconcile()


class TestBalances(LedgerTestCase):
    def test_initial_snapshot(self):
        snap = self.ledger("50").snapshot()
        self.assertEqual(snap.cap_usd, D("50.00"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("50.00"))

    def test_reserve_reduces_available(self):
        led = self.ledger()
        snap = led.reserve("a", "10.00")
        self.assertEqual(snap.reserved_usd, D("10.00"))
        self.assertEqual(snap.available_usd, D("90.00"))
        self.assertReconciles(led)

    def test_settle_at_hold_has_no_release(self):
        led = self.ledger()
        led.reserve("a", "10.00")
        snap = led.settle("a", "10.00")
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("10.00"))
        self.assertEqual(snap.available_usd, D("90.00"))
        self.assertEqual(led.audit_log[-1].released_usd, D("0.00"))
        self.assertEqual(led.audit_log[-1].excess_usd, D("0.00"))
        self.assertReconciles(led)

    def test_settle_below_hold_partial_refund(self):
        led = self.ledger()
        led.reserve("a", "10.00")
        snap = led.settle("a", "4.25")
        self.assertEqual(snap.settled_usd, D("4.25"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("95.75"))
        self.assertEqual(led.audit_log[-1].released_usd, D("5.75"))
        totals = self.assertReconciles(led)
        self.assertEqual(totals["released_usd"], "5.75")
        self.assertEqual(totals["on_hold_usd"], "0.00")

    def test_settle_above_hold_accepted_when_free_budget_covers_excess(self):
        led = self.ledger("100.00")
        led.reserve("a", "10.00")
        led.reserve("b", "10.00")  # available = 80.00
        snap = led.settle("a", "15.00")  # excess 5.00 <= 80.00
        self.assertEqual(snap.settled_usd, D("15.00"))
        self.assertEqual(snap.reserved_usd, D("10.00"))
        self.assertEqual(snap.available_usd, D("75.00"))
        self.assertEqual(led.audit_log[-1].excess_usd, D("5.00"))
        totals = self.assertReconciles(led)
        self.assertEqual(totals["excess_usd"], "5.00")

    def test_settle_above_hold_refused_when_excess_exceeds_free_budget(self):
        led = self.ledger("20.00")
        led.reserve("a", "10.00")
        led.reserve("b", "10.00")  # available = 0.00
        with self.assertRaises(BudgetExceededError):
            led.settle("a", "10.01")
        self.assertEqual(led.step_state("a"), StepState.OPEN)
        self.assertEqual(led.snapshot().settled_usd, D("0.00"))
        self.assertEqual(len(led.audit_log), 2)
        self.assertReconciles(led)

    def test_settle_above_hold_exactly_free_budget_accepted(self):
        led = self.ledger("20.00")
        led.reserve("a", "10.00")
        led.reserve("b", "5.00")  # available = 5.00
        led.settle("a", "15.00")  # excess exactly 5.00
        snap = led.snapshot()
        self.assertEqual(snap.available_usd, D("0.00"))
        self.assertReconciles(led)

    def test_release_returns_whole_hold(self):
        led = self.ledger()
        led.reserve("a", "10.00")
        snap = led.release("a")
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("100.00"))
        self.assertEqual(led.step_state("a"), StepState.RELEASED)
        totals = self.assertReconciles(led)
        self.assertEqual(totals["released_usd"], "10.00")

    def test_reconcile_with_open_step_counts_on_hold(self):
        led = self.ledger()
        led.reserve("a", "10.00")
        led.reserve("b", "3.00")
        led.settle("a", "2.00")
        totals = self.assertReconciles(led)
        self.assertEqual(totals["on_hold_usd"], "3.00")
        self.assertEqual(totals["settled_usd"], "2.00")
        self.assertEqual(totals["released_usd"], "8.00")

    def test_reconcile_after_every_kind_of_step(self):
        led = self.ledger("100.00")
        led.reserve("below", "10.00")
        self.assertReconciles(led)
        led.settle("below", "3.00")
        self.assertReconciles(led)
        led.reserve("exact", "10.00")
        self.assertReconciles(led)
        led.settle("exact", "10.00")
        self.assertReconciles(led)
        led.reserve("above", "10.00")
        self.assertReconciles(led)
        led.settle("above", "12.50")
        self.assertReconciles(led)
        led.reserve("released", "7.00")
        self.assertReconciles(led)
        led.release("released")
        self.assertReconciles(led)
        led.reserve("open", "4.00")
        totals = self.assertReconciles(led)
        self.assertEqual(totals["on_hold_usd"], "4.00")
        self.assertEqual(totals["excess_usd"], "2.50")

    def test_reconcile_detects_corrupted_state(self):
        led = self.ledger()
        led.reserve("a", "10.00")
        led._settled += D("1.00")  # simulate corruption
        with self.assertRaises(ReconciliationError):
            led.reconcile()


class TestCentRounding(LedgerTestCase):
    def test_cap_rounds_half_up_to_cents(self):
        self.assertEqual(self.ledger("10.005").workflow_cap_usd, D("10.01"))
        self.assertEqual(self.ledger("10.004").workflow_cap_usd, D("10.00"))

    def test_hold_rounds_half_up_to_cents(self):
        led = self.ledger()
        led.reserve("a", "1.005")
        self.assertEqual(led.snapshot().reserved_usd, D("1.01"))

    def test_actual_rounds_half_up_to_cents(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        led.settle("a", "2.345")
        self.assertEqual(led.snapshot().settled_usd, D("2.35"))
        self.assertEqual(led.audit_log[-1].released_usd, D("2.65"))
        self.assertReconciles(led)

    def test_sub_cent_positive_hold_rounds_to_zero(self):
        led = self.ledger()
        led.reserve("a", "0.004")
        self.assertEqual(led.snapshot().reserved_usd, D("0.00"))
        self.assertReconciles(led)

    def test_float_amounts_rejected(self):
        with self.assertRaises(InvalidAmountError):
            self.ledger(10.0)
        led = self.ledger()
        with self.assertRaises(InvalidAmountError):
            led.reserve("a", 1.5)

    def test_non_numeric_string_rejected(self):
        with self.assertRaises(InvalidAmountError):
            self.ledger("ten")

    def test_non_finite_rejected(self):
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(InvalidAmountError, msg=bad):
                self.ledger(bad)


class TestNegativeAmountsSignCheckedBeforeRounding(LedgerTestCase):
    def test_negative_cap_minus_004_rejected(self):
        with self.assertRaises(InvalidAmountError):
            self.ledger("-0.004")

    def test_negative_cap_rejected(self):
        with self.assertRaises(InvalidAmountError):
            self.ledger("-1")

    def test_negative_hold_minus_004_rejected(self):
        led = self.ledger()
        with self.assertRaises(InvalidAmountError):
            led.reserve("a", "-0.004")
        self.assertEqual(led.audit_log, ())
        self.assertReconciles(led)

    def test_negative_hold_decimal_rejected(self):
        led = self.ledger()
        with self.assertRaises(InvalidAmountError):
            led.reserve("a", D("-0.004"))

    def test_negative_actual_minus_004_rejected(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        with self.assertRaises(InvalidAmountError):
            led.settle("a", "-0.004")
        self.assertEqual(led.step_state("a"), StepState.OPEN)
        self.assertEqual(led.snapshot().settled_usd, D("0.00"))
        self.assertReconciles(led)

    def test_negative_actual_decimal_rejected(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        with self.assertRaises(InvalidAmountError):
            led.settle("a", D("-0.004"))

    def test_negative_zero_string_hold_accepted_as_zero(self):
        # "-0" is not negative; it is exactly zero.
        led = self.ledger()
        led.reserve("a", "-0")
        self.assertEqual(led.snapshot().reserved_usd, D("0.00"))


class TestOverBudgetRefusal(LedgerTestCase):
    def test_reserve_over_cap_refused(self):
        led = self.ledger("10.00")
        led.reserve("a", "7.00")
        with self.assertRaises(BudgetExceededError):
            led.reserve("b", "3.01")
        self.assertNotIn("b", [e.step_id for e in led.audit_log])
        self.assertEqual(led.snapshot().reserved_usd, D("7.00"))
        self.assertReconciles(led)

    def test_reserve_exactly_cap_accepted(self):
        led = self.ledger("10.00")
        led.reserve("a", "7.00")
        led.reserve("b", "3.00")
        self.assertEqual(led.snapshot().available_usd, D("0.00"))
        self.assertReconciles(led)

    def test_reserve_over_cap_after_settlement_refused(self):
        led = self.ledger("10.00")
        led.reserve("a", "10.00")
        led.settle("a", "10.00")
        with self.assertRaises(BudgetExceededError):
            led.reserve("b", "0.01")
        self.assertReconciles(led)

    def test_sub_cent_hold_over_cap_refused_after_rounding(self):
        led = self.ledger("10.00")
        led.reserve("a", "10.00")
        # 0.004 rounds to 0.00, so it fits; 0.005 rounds to 0.01 and does not.
        led.reserve("zero", "0.004")
        with self.assertRaises(BudgetExceededError):
            led.reserve("one", "0.005")
        self.assertReconciles(led)


class TestInvalidTransitions(LedgerTestCase):
    def test_duplicate_reservation_refused(self):
        led = self.ledger()
        led.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1.00")
        self.assertEqual(led.snapshot().reserved_usd, D("1.00"))
        self.assertReconciles(led)

    def test_duplicate_after_settlement_refused(self):
        led = self.ledger()
        led.reserve("a", "1.00")
        led.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1.00")

    def test_duplicate_after_release_refused(self):
        led = self.ledger()
        led.reserve("a", "1.00")
        led.release("a")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1.00")

    def test_settle_unreserved_step_refused(self):
        led = self.ledger()
        with self.assertRaises(UnknownStepError):
            led.settle("ghost", "1.00")
        self.assertEqual(led.audit_log, ())

    def test_release_unreserved_step_refused(self):
        led = self.ledger()
        with self.assertRaises(UnknownStepError):
            led.release("ghost")

    def test_double_settle_refused(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        led.settle("a", "5.00")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1.00")
        self.assertEqual(led.snapshot().settled_usd, D("5.00"))
        self.assertReconciles(led)

    def test_settle_after_release_refused(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        led.release("a")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1.00")

    def test_release_after_settle_refused(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        led.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            led.release("a")
        self.assertReconciles(led)

    def test_double_release_refused(self):
        led = self.ledger()
        led.reserve("a", "5.00")
        led.release("a")
        with self.assertRaises(InvalidTransitionError):
            led.release("a")

    def test_empty_step_id_refused(self):
        led = self.ledger()
        with self.assertRaises(ValueError):
            led.reserve("  ", "1.00")


class TestAuditLog(LedgerTestCase):
    def test_entries_ordered_with_sequence_numbers(self):
        led = self.ledger("100.00")
        led.reserve("a", "10.00")
        led.reserve("b", "5.00")
        led.settle("a", "12.00")
        led.release("b")
        log = led.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])

    def test_entries_carry_balance_snapshots(self):
        led = self.ledger("100.00")
        led.reserve("a", "10.00")
        led.settle("a", "4.00")
        first, second = led.audit_log
        self.assertEqual(first.balance.reserved_usd, D("10.00"))
        self.assertEqual(second.balance.reserved_usd, D("0.00"))
        self.assertEqual(second.balance.settled_usd, D("4.00"))
        self.assertEqual(second.balance.available_usd, D("96.00"))
        self.assertEqual(second.as_dict()["balance"]["available_usd"], "96.00")

    def test_refused_operations_not_logged(self):
        led = self.ledger("10.00")
        led.reserve("a", "10.00")
        with self.assertRaises(BudgetExceededError):
            led.reserve("b", "1.00")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1.00")
        self.assertEqual(len(led.audit_log), 1)

    def test_audit_log_is_immutable_view(self):
        led = self.ledger()
        led.reserve("a", "1.00")
        self.assertIsInstance(led.audit_log, tuple)


class TestSnapshotDeterminism(LedgerTestCase):
    def test_same_steps_give_identical_snapshots(self):
        def run():
            led = self.ledger("30.00")
            led.reserve("a", "10.005")
            led.settle("a", "2.345")
            led.reserve("b", "4.00")
            return [e.as_dict() for e in led.audit_log], led.snapshot().as_dict()

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
