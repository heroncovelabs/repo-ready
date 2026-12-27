import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_103 import (
    BalanceSnapshot,
    DagCostLedger,
    LedgerError,
    to_cents,
)

D = Decimal


class TestDecimalAndRounding(unittest.TestCase):
    def test_cent_rounding_is_half_up(self) -> None:
        self.assertEqual(to_cents("1.005"), D("1.01"))
        self.assertEqual(to_cents("1.004"), D("1.00"))
        self.assertEqual(to_cents("2.675"), D("2.68"))

    def test_int_and_str_inputs_are_exact(self) -> None:
        self.assertEqual(to_cents(3), D("3.00"))
        self.assertEqual(to_cents("0.10"), D("0.10"))

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(0.1)

    def test_bool_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(True)

    def test_non_finite_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("NaN")
        with self.assertRaises(LedgerError):
            to_cents("Infinity")

    def test_negative_sub_cent_cap_is_refused_before_rounding(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("wf", "-0.004")

    def test_negative_sub_cent_hold_is_refused_before_rounding(self) -> None:
        ledger = DagCostLedger("wf", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.audit_log(), ())

    def test_negative_sub_cent_charge_is_refused_before_rounding(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertTrue(ledger.reconcile())

    def test_positive_sub_cent_amount_rounds_to_zero_and_is_allowed(self) -> None:
        ledger = DagCostLedger("wf", "0.004")
        self.assertEqual(ledger.workflow_cap_usd, D("0.00"))
        ledger.reserve("a", "0.004")
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertTrue(ledger.reconcile())


class TestBalances(unittest.TestCase):
    def test_snapshot_fields_after_reserve(self) -> None:
        ledger = DagCostLedger("wf", "10.00")
        snap = ledger.reserve("a", "4.00")
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("4.00"), D("0.00"), D("6.00")))

    def test_snapshot_is_deterministic(self) -> None:
        a = DagCostLedger("wf", "10")
        b = DagCostLedger("wf", "10")
        for ledger in (a, b):
            ledger.reserve("x", "2.5")
            ledger.reserve("y", "1.25")
            ledger.settle("x", "2.00")
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.audit_log(), b.audit_log())

    def test_audit_log_is_ordered(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "1")
        ledger.reserve("b", "2")
        ledger.release("a")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("release", "a")])


class TestReconciliation(unittest.TestCase):
    def test_reconciles_when_charged_below_hold(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "3.00")
        self.assertTrue(ledger.reconcile())
        self.assertEqual(ledger.snapshot().available, D("7.00"))

    def test_reconciles_when_charged_exactly_at_hold(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        self.assertTrue(ledger.reconcile())
        self.assertEqual(ledger.snapshot().available, D("5.00"))

    def test_reconciles_when_charged_above_hold_within_free_budget(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "6.50")
        self.assertTrue(ledger.reconcile())
        self.assertEqual(ledger.snapshot().settled, D("6.50"))
        self.assertEqual(ledger.snapshot().available, D("3.50"))

    def test_reconciles_when_released(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        ledger.release("a")
        self.assertTrue(ledger.reconcile())
        self.assertEqual(ledger.snapshot().available, D("10.00"))

    def test_reconciles_while_still_open(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        self.assertTrue(ledger.reconcile())

    def test_reconciles_across_mixed_steps(self) -> None:
        ledger = DagCostLedger("wf", "20")
        ledger.reserve("below", "4.00")
        self.assertTrue(ledger.reconcile())
        ledger.reserve("exact", "3.00")
        self.assertTrue(ledger.reconcile())
        ledger.reserve("above", "2.00")
        self.assertTrue(ledger.reconcile())
        ledger.reserve("released", "1.00")
        ledger.reserve("open", "1.00")
        self.assertTrue(ledger.reconcile())
        ledger.settle("below", "1.25")
        self.assertTrue(ledger.reconcile())
        ledger.settle("exact", "3.00")
        self.assertTrue(ledger.reconcile())
        ledger.settle("above", "2.75")
        self.assertTrue(ledger.reconcile())
        ledger.release("released")
        self.assertTrue(ledger.reconcile())
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertTrue(ledger.reconcile())

    def test_excess_is_counted_in_reconciliation(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "3.00")
        # holds 1.00 + excess 2.00 == settled 3.00 + released 0 + open 0
        self.assertTrue(ledger.reconcile())
        self.assertEqual(ledger.snapshot().available, D("7.00"))


class TestPartialRefunds(unittest.TestCase):
    def test_settle_below_hold_refunds_remainder(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "1.20")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("1.20"))
        self.assertEqual(snap.available, D("8.80"))
        self.assertEqual(ledger.audit_log()[-1].detail, "refund=3.80")

    def test_settle_at_zero_refunds_full_hold(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.available, D("10.00"))

    def test_refund_rounds_actual_to_cents(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "1.00")
        snap = ledger.settle("a", "0.404")
        self.assertEqual(snap.settled, D("0.40"))
        self.assertEqual(snap.available, D("9.60"))


class TestOverBudgetRefusal(unittest.TestCase):
    def test_reserve_over_cap_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, D("6.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = DagCostLedger("wf", "10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_reserve_counts_settled_spend(self) -> None:
        ledger = DagCostLedger("wf", "10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5.01")
        self.assertTrue(ledger.reconcile())

    def test_charge_above_hold_beyond_free_budget_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")  # free budget now 2.00
        with self.assertRaises(LedgerError):
            ledger.settle("a", "6.01")  # excess 2.01 > 2.00
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertTrue(ledger.reconcile())

    def test_charge_above_hold_exactly_free_budget_is_accepted(self) -> None:
        ledger = DagCostLedger("wf", "10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")
        ledger.settle("a", "6.00")  # excess 2.00 == free budget
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertTrue(ledger.reconcile())

    def test_charge_above_hold_at_cap_with_no_free_budget_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "5.00")
        ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertTrue(ledger.reconcile())


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_reserve_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("wf", "10").reserve("a", "-1")

    def test_negative_cap_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("wf", "-1")

    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_duplicate_reservation_after_settle_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("wf", "10").settle("ghost", "1")

    def test_release_unreserved_step_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("wf", "10").release("ghost")

    def test_settle_twice_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertTrue(ledger.reconcile())

    def test_settle_after_release_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")

    def test_release_after_settle_is_refused(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_refused_transition_leaves_no_audit_entry(self) -> None:
        ledger = DagCostLedger("wf", "10")
        ledger.reserve("a", "2")
        before = len(ledger.audit_log())
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        self.assertEqual(len(ledger.audit_log()), before)

    def test_empty_step_id_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("wf", "10").reserve("", "1")


if __name__ == "__main__":
    unittest.main()
