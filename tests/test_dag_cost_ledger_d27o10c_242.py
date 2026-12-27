import unittest
from decimal import Decimal as D

from repo_ready.dag_cost_ledger_d27o10c_242 import (
    BudgetExceededError,
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    StepState,
    UnknownStepError,
    WorkflowCostLedger,
)


def _ledger(cap="100.00"):
    return WorkflowCostLedger(D(cap))


class ReconcileMixin:
    def assertReconciles(self, ledger):
        report = ledger.reconcile()
        self.assertTrue(report.balanced, report)


class TestCentRounding(ReconcileMixin, unittest.TestCase):
    def test_hold_rounds_half_up_to_cents(self):
        ledger = _ledger()
        snap = ledger.reserve("a", D("1.005"))
        self.assertEqual(snap.reserved, D("1.01"))
        self.assertEqual(snap.as_dict()["reserved"], "1.01")

    def test_charge_rounds_half_up_to_cents(self):
        ledger = _ledger()
        ledger.reserve("a", D("2.00"))
        snap = ledger.settle("a", D("1.004"))
        self.assertEqual(snap.settled, D("1.00"))
        self.assertEqual(snap.as_dict()["settled"], "1.00")
        self.assertEqual(ledger.audit_log[-1].amount, D("1.00"))

    def test_cap_rounds_to_cents(self):
        self.assertEqual(_ledger("10.555").cap, D("10.56"))

    def test_rounded_hold_counts_in_available(self):
        ledger = _ledger("1.00")
        ledger.reserve("a", D("0.004"))  # rounds to 0.00
        self.assertEqual(ledger.snapshot().available, D("1.00"))
        self.assertEqual(ledger.snapshot().as_dict()["available"], "1.00")


class TestNegativeAndNonFinite(unittest.TestCase):
    def test_negative_cap_refused(self):
        with self.assertRaises(InvalidAmountError):
            _ledger("-1.00")

    def test_negative_cap_0004_refused_before_rounding(self):
        # -0.004 rounds to -0.00, which is not below zero; must still be refused.
        with self.assertRaises(InvalidAmountError):
            _ledger("-0.004")

    def test_negative_hold_0004_refused_before_rounding(self):
        ledger = _ledger()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", D("-0.004"))
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_0004_refused_before_rounding(self):
        ledger = _ledger()
        ledger.reserve("a", D("5.00"))
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", D("-0.004"))
        self.assertEqual(ledger.state_of("a"), StepState.HELD)
        self.assertTrue(ledger.reconcile().balanced)

    def test_negative_hold_refused(self):
        with self.assertRaises(InvalidAmountError):
            _ledger().reserve("a", D("-1"))

    def test_negative_charge_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("1"))
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", D("-1"))

    def test_float_rejected(self):
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(10.0)
        ledger = _ledger()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)

    def test_non_finite_rejected(self):
        with self.assertRaises(InvalidAmountError):
            _ledger("NaN")
        with self.assertRaises(InvalidAmountError):
            _ledger("Infinity")

    def test_empty_step_id_rejected(self):
        with self.assertRaises(LedgerError):
            _ledger().reserve("", D("1"))


class TestBudget(ReconcileMixin, unittest.TestCase):
    def test_reserve_over_cap_refused(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("7.00"))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", D("3.01"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_reserve_exactly_cap_allowed(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("10.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_charge_within_hold_reconciles(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.settle("a", D("1.25"))
        report = ledger.reconcile()
        self.assertEqual(report.settled, D("1.25"))
        self.assertEqual(report.released, D("2.75"))
        self.assertEqual(report.still_on_hold, D("0.00"))
        self.assertEqual(report.excess, D("0.00"))
        self.assertTrue(report.balanced)

    def test_charge_exactly_at_hold_reconciles(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.settle("a", D("4.00"))
        report = ledger.reconcile()
        self.assertEqual(report.settled, D("4.00"))
        self.assertEqual(report.released, D("0.00"))
        self.assertTrue(report.balanced)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.reserve("b", D("3.00"))  # available = 10 - 4 - 3 = 3.00
        snap = ledger.settle("a", D("6.50"))  # excess 2.50 <= available 3.00
        self.assertEqual(snap.settled, D("6.50"))
        self.assertEqual(snap.reserved, D("3.00"))
        self.assertEqual(snap.available, D("0.50"))
        report = ledger.reconcile()
        self.assertEqual(report.excess, D("2.50"))
        self.assertEqual(report.holds, D("7.00"))
        self.assertEqual(report.settled, D("6.50"))
        self.assertEqual(report.released, D("0.00"))
        self.assertEqual(report.still_on_hold, D("3.00"))
        self.assertTrue(report.balanced)
        self.assertEqual(ledger.audit_log[-1].excess, D("2.50"))

    def test_charge_above_hold_refused_when_excess_exceeds_free_budget(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.reserve("b", D("3.00"))  # available = 3.00, the excess limit
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", D("7.01"))  # excess 3.01 > 3.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.state_of("a"), StepState.HELD)
        self.assertTrue(ledger.reconcile().balanced)

    def test_charge_above_hold_exactly_free_budget_accepted(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.reserve("b", D("3.00"))  # available = 3.00
        ledger.settle("a", D("7.00"))  # excess 3.00 == available
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_charge_above_hold_refused_when_nothing_free(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("10.00"))
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", D("10.01"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_reconcile_after_released_step(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("6.00"))
        ledger.reserve("b", D("2.00"))
        ledger.release("a")
        report = ledger.reconcile()
        self.assertEqual(report.released, D("6.00"))
        self.assertEqual(report.still_on_hold, D("2.00"))
        self.assertTrue(report.balanced)

    def test_reconcile_mixed_steps(self):
        ledger = _ledger("20.00")
        ledger.reserve("below", D("5.00"))
        ledger.reserve("exact", D("5.00"))
        ledger.reserve("above", D("5.00"))
        ledger.reserve("released", D("3.00"))
        ledger.reserve("open", D("1.00"))
        ledger.settle("below", D("2.00"))
        self.assertTrue(ledger.reconcile().balanced)
        ledger.settle("exact", D("5.00"))
        self.assertTrue(ledger.reconcile().balanced)
        ledger.settle("above", D("6.00"))  # excess 1.00, available 4.00 covers it
        self.assertTrue(ledger.reconcile().balanced)
        ledger.release("released")
        self.assertTrue(ledger.reconcile().balanced)
        report = ledger.reconcile()
        self.assertEqual(report.holds, D("19.00"))
        self.assertEqual(report.excess, D("1.00"))
        self.assertEqual(report.settled, D("13.00"))
        self.assertEqual(report.released, D("6.00"))  # below 3.00 + released step 3.00
        self.assertEqual(report.still_on_hold, D("1.00"))
        self.assertEqual(report.holds + report.excess,
                         report.settled + report.released + report.still_on_hold)


class TestPartialRefund(ReconcileMixin, unittest.TestCase):
    def test_settlement_releases_remainder(self):
        ledger = _ledger("50.00")
        ledger.reserve("a", D("12.34"))
        ledger.settle("a", D("10.00"))
        report = ledger.reconcile()
        self.assertEqual(report.released, D("2.34"))
        self.assertEqual(ledger.snapshot().available, D("40.00"))
        self.assertTrue(report.balanced)

    def test_full_refund_on_zero_charge(self):
        ledger = _ledger("50.00")
        ledger.reserve("a", D("12.34"))
        ledger.settle("a", D("0"))
        self.assertEqual(ledger.reconcile().released, D("12.34"))
        self.assertEqual(ledger.snapshot().available, D("50.00"))

    def test_release_gives_full_refund(self):
        ledger = _ledger("50.00")
        ledger.reserve("a", D("12.34"))
        snap = ledger.release("a")
        self.assertEqual(snap.available, D("50.00"))
        self.assertEqual(ledger.reconcile().released, D("12.34"))
        self.assertTrue(ledger.reconcile().balanced)


class TestSnapshotAndAudit(unittest.TestCase):
    def test_snapshot_fields(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.settle("a", D("3.00"))
        ledger.reserve("b", D("2.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap": "10.00", "reserved": "2.00", "settled": "3.00", "available": "5.00",
        })

    def test_audit_log_ordered(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        ledger.reserve("b", D("2.00"))
        ledger.settle("a", D("3.00"))
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].as_dict(), {
            "seq": 3, "action": "settle", "step_id": "a", "amount": "3.00", "excess": "0.00",
        })

    def test_refused_operations_not_logged(self):
        ledger = _ledger("10.00")
        ledger.reserve("a", D("4.00"))
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_deterministic_across_instances(self):
        def run():
            l = _ledger("10.00")
            l.reserve("x", D("1.111"))
            l.reserve("y", D("2.222"))
            l.settle("y", D("3.00"))
            return [e.as_dict() for e in l.audit_log], l.snapshot().as_dict()
        self.assertEqual(run(), run())


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("1"))
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1"))

    def test_duplicate_reservation_after_release_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("1"))
        ledger.release("a")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1"))

    def test_settle_unreserved_step_refused(self):
        with self.assertRaises(UnknownStepError):
            _ledger().settle("ghost", D("1"))

    def test_release_unreserved_step_refused(self):
        with self.assertRaises(UnknownStepError):
            _ledger().release("ghost")

    def test_double_settle_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("5"))
        ledger.settle("a", D("2"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_settle_after_release_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("5"))
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1"))

    def test_release_after_settle_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("5"))
        ledger.settle("a", D("2"))
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertTrue(ledger.reconcile().balanced)

    def test_double_release_refused(self):
        ledger = _ledger()
        ledger.reserve("a", D("5"))
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")


if __name__ == "__main__":
    unittest.main()
