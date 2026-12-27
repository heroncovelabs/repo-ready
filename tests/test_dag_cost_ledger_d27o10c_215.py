import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_215 import (
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)

D = Decimal


class _Base(unittest.TestCase):
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)
        self.assertEqual(rec.excess, D("0.00"))


class TestAmounts(_Base):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), D("1.01"))
        self.assertEqual(to_cents("1.004"), D("1.00"))
        self.assertEqual(to_cents(D("2.675")), D("2.68"))
        self.assertEqual(to_cents(7), D("7.00"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(1.5)

    def test_bool_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(True)

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("NaN")
        with self.assertRaises(LedgerError):
            to_cents("Infinity")

    def test_negative_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-1.00")

    def test_negative_fraction_below_cent_rejected_before_rounding(self) -> None:
        # -0.004 rounds to -0.00, which must not pass as a valid amount.
        with self.assertRaises(LedgerError):
            to_cents("-0.004")

    def test_negative_zero_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0")

    def test_zero_accepted(self) -> None:
        self.assertEqual(to_cents("0"), D("0.00"))


class TestNegativeCap(_Base):
    def test_cap_minus_0004_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("-0.004"))

    def test_cap_minus_one_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_cap_rounds_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, D("10.01"))


class TestNegativeHoldAndCharge(_Base):
    def test_hold_minus_0004_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertEqual(ledger.audit_log()[-1].action, "cap")

    def test_charge_minus_0004_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, D("5.00"))
        self.assertBalanced(ledger)

    def test_negative_hold_amount_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-3")


class TestReservations(_Base):
    def test_snapshot_after_reserve(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("100.00"))
        self.assertEqual(snap.reserved, D("30.10"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("69.90"))
        self.assertBalanced(ledger)

    def test_exact_cap_reservation_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_over_commit_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertBalanced(ledger)

    def test_over_commit_refused_after_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")
        self.assertBalanced(ledger)

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_duplicate_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertBalanced(ledger)

    def test_blank_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1")


class TestSettlement(_Base):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        refund = ledger.settle("a", "1.25")
        self.assertEqual(refund, D("2.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("1.25"))
        self.assertEqual(snap.available, D("8.75"))
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        refund = ledger.settle("a", "4")
        self.assertEqual(refund, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("4.00"))
        self.assertEqual(snap.available, D("6.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "4.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("4.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_even_with_free_budget(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5")
        self.assertEqual(ledger.snapshot().available, D("96.00"))
        self.assertBalanced(ledger)
        # The step is still open and can be settled correctly afterwards.
        ledger.settle("a", "4")
        self.assertBalanced(ledger)

    def test_charge_rounds_before_compare_to_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        # 1.004 rounds to 1.00, which is exactly the hold, so accepted.
        self.assertEqual(ledger.settle("a", "1.004"), D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_rounding_up_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.005")
        self.assertBalanced(ledger)

    def test_zero_hold_zero_charge(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0")
        self.assertEqual(ledger.settle("a", "0"), D("0.00"))
        self.assertBalanced(ledger)


class TestRelease(_Base):
    def test_release_frees_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        self.assertEqual(ledger.release("a"), D("6.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("10.00"))
        self.assertBalanced(ledger)

    def test_reconcile_with_open_settled_and_released(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "5")
        ledger.reserve("c", "5")
        ledger.settle("a", "3")
        ledger.release("b")
        rec = ledger.reconcile()
        self.assertEqual(rec.total_held, D("15.00"))
        self.assertEqual(rec.total_settled, D("3.00"))
        self.assertEqual(rec.total_released, D("7.00"))
        self.assertEqual(rec.open_holds, D("5.00"))
        self.assertTrue(rec.balanced)


class TestInvalidTransitions(_Base):
    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        self.assertBalanced(ledger)

    def test_release_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertBalanced(ledger)

    def test_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertBalanced(ledger)

    def test_release_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_double_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_refused_operations_not_logged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        before = len(ledger.audit_log())
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("zzz", "1")
        self.assertEqual(len(ledger.audit_log()), before)


class TestAuditAndSnapshots(_Base):
    def test_audit_log_ordered_and_complete(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "1")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [e.action for e in log],
            ["cap", "reserve", "reserve", "settle", "release"],
        )
        self.assertEqual(log[3].step_id, "a")
        self.assertEqual(log[3].amount, D("1.00"))
        self.assertEqual(log[3].refund, D("3.00"))
        self.assertEqual(log[4].refund, D("3.00"))
        self.assertEqual(log[-1].available_after, D("9.00"))

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "2.345")
            ledger.settle("a", "1.111")
            return ledger.snapshot(), ledger.audit_log()

        self.assertEqual(run(), run())

    def test_snapshot_is_immutable_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.snapshot()
        ledger.reserve("a", "1")
        self.assertEqual(snap.reserved, D("0.00"))


if __name__ == "__main__":
    unittest.main()
