import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_103 import (
    CostLedger,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    to_cents,
)

D = Decimal


class ReconcileMixin:
    def assertReconciles(self, ledger: CostLedger) -> None:
        totals = ledger.reconcile()  # raises LedgerError on mismatch
        self.assertEqual(
            D(totals["holds"]) + D(totals["excess"]),
            D(totals["settled"]) + D(totals["released"]) + D(totals["reserved"]),
        )


class TestBalances(unittest.TestCase):
    def test_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = CostLedger("100.00")
        ledger.reserve("a", "30.00")
        ledger.reserve("b", "20.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("100.00"))
        self.assertEqual(snap.reserved, D("50.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("50.00"))

        ledger.settle("a", "25.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("20.00"))
        self.assertEqual(snap.settled, D("25.00"))
        self.assertEqual(snap.available, D("55.00"))

    def test_all_arithmetic_is_decimal(self) -> None:
        ledger = CostLedger(10)
        ledger.reserve("a", "1.5")
        self.assertIsInstance(ledger.available, Decimal)
        self.assertIsInstance(ledger.reserved, Decimal)
        self.assertIsInstance(ledger.settled, Decimal)
        self.assertIsInstance(ledger.snapshot().available, Decimal)

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            CostLedger(10.0)
        ledger = CostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        self.assertEqual(ledger.reserved, D("0.00"))


class TestExactCentRounding(unittest.TestCase):
    def test_decimal_sum_is_exact(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.reserved, D("0.30"))
        self.assertEqual(ledger.available, D("0.70"))

    def test_half_up_rounding_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("1.005"), D("1.01"))
        self.assertEqual(to_cents("2.675"), D("2.68"))

    def test_sub_half_cent_rounds_down_to_zero(self) -> None:
        self.assertEqual(to_cents("0.004"), D("0.00"))

    def test_cap_rounded_to_cents(self) -> None:
        ledger = CostLedger("1.999")
        self.assertEqual(ledger.cap, D("2.00"))

    def test_hold_rounded_to_cents(self) -> None:
        ledger = CostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.234"), D("1.23"))
        self.assertEqual(ledger.reserved, D("1.23"))

    def test_charge_rounded_to_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.995")
        self.assertEqual(ledger.settled, D("5.00"))
        self.assertEqual(ledger.reconcile()["released"], "0.00")

    def test_negative_zero_is_zero(self) -> None:
        self.assertEqual(to_cents("-0"), D("0.00"))
        self.assertEqual(to_cents("-0.00"), D("0.00"))


class TestNegativeAmountsCheckedBeforeRounding(ReconcileMixin, unittest.TestCase):
    def test_negative_sub_cent_cap_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("-0.004")

    def test_negative_sub_cent_hold_is_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertIsNone(ledger.step_status("a"))

    def test_negative_sub_cent_charge_is_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.step_status("a"), "reserved")
        self.assertEqual(ledger.settled, D("0.00"))
        self.assertReconciles(ledger)

    def test_negative_cent_amounts_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        with self.assertRaises(ValueError):
            ledger.reserve("a", -5)

    def test_non_finite_and_malformed_amounts_are_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "abc")
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_hold_beyond_available_is_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertIsNone(ledger.step_status("b"))
        self.assertEqual(ledger.available, D("3.00"))
        self.assertReconciles(ledger)

    def test_hold_exactly_available_is_accepted(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.available, D("0.00"))

    def test_charge_above_hold_refused_without_free_budget(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.available, D("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "6.01")
        self.assertEqual(ledger.step_status("a"), "reserved")
        self.assertEqual(ledger.settled, D("0.00"))
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_accepted_within_free_budget(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        released = ledger.settle("a", "5.50")
        self.assertEqual(released, D("0.00"))
        self.assertEqual(ledger.settled, D("5.50"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.available, D("4.50"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_accepted_up_to_exact_free_budget(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "10.00")
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciles(ledger)


class TestPartialRefunds(ReconcileMixin, unittest.TestCase):
    def test_settle_below_hold_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        released = ledger.settle("a", "7.00")
        self.assertEqual(released, D("3.00"))
        self.assertEqual(ledger.settled, D("7.00"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.available, D("3.00"))
        self.assertReconciles(ledger)

    def test_settle_to_zero_refunds_full_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.settle("a", "0"), D("10.00"))
        self.assertEqual(ledger.available, D("10.00"))
        self.assertReconciles(ledger)

    def test_settle_exactly_at_hold_releases_nothing(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        self.assertEqual(ledger.settle("a", "3.00"), D("0.00"))
        self.assertEqual(ledger.settled, D("3.00"))
        self.assertEqual(ledger.available, D("7.00"))
        self.assertReconciles(ledger)

    def test_refund_allows_new_reservation(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "2.00")
        ledger.reserve("b", "8.00")
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciles(ledger)

    def test_release_returns_full_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.release("a"), D("4.00"))
        self.assertEqual(ledger.step_status("a"), "released")
        self.assertEqual(ledger.available, D("10.00"))
        self.assertReconciles(ledger)


class TestReconciliationAfterEachStep(ReconcileMixin, unittest.TestCase):
    def test_charged_below_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        self.assertReconciles(ledger)
        ledger.settle("a", "3.00")
        self.assertReconciles(ledger)

    def test_charged_exactly_at_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        self.assertReconciles(ledger)
        ledger.settle("a", "5.00")
        self.assertReconciles(ledger)

    def test_charged_above_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        self.assertReconciles(ledger)
        ledger.settle("a", "6.25")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile()["excess"], "1.25")

    def test_released(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        self.assertReconciles(ledger)
        ledger.release("a")
        self.assertReconciles(ledger)

    def test_still_open(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "2.00")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile()["reserved"], "7.00")

    def test_mixed_sequence(self) -> None:
        ledger = CostLedger("20.00")
        ledger.reserve("a", "5.00")
        self.assertReconciles(ledger)
        ledger.reserve("b", "4.00")
        self.assertReconciles(ledger)
        ledger.settle("a", "2.00")
        self.assertReconciles(ledger)
        ledger.settle("b", "4.50")
        self.assertReconciles(ledger)
        ledger.reserve("c", "3.00")
        self.assertReconciles(ledger)
        ledger.release("c")
        self.assertReconciles(ledger)
        ledger.reserve("d", "6.00")
        self.assertReconciles(ledger)

    def test_reconcile_detects_inconsistency(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger._total_holds += D("0.01")  # simulate corrupted state
        with self.assertRaises(LedgerError):
            ledger.reconcile()


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.reserved, D("1.00"))

    def test_reservation_of_settled_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.settled, D("0.00"))

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.settled, D("1.00"))

    def test_settle_after_release_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")

    def test_release_after_settle_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_empty_step_id_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("", "1.00")

    def test_refused_transitions_leave_no_audit_entries(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        before = len(ledger.audit_log)
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "1.00")
        self.assertEqual(len(ledger.audit_log), before)


class TestSnapshotAndAuditLog(unittest.TestCase):
    def _run(self) -> CostLedger:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "2.50")
        ledger.release("b")
        return ledger

    def test_snapshots_are_deterministic(self) -> None:
        first = self._run().snapshot().as_dict()
        second = self._run().snapshot().as_dict()
        self.assertEqual(first, second)
        self.assertEqual(
            first,
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )

    def test_audit_log_is_ordered(self) -> None:
        log = self._run().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )

    def test_audit_entries_record_amounts_and_balances(self) -> None:
        log = self._run().audit_log
        settle = log[2]
        self.assertEqual(settle.amount, D("2.50"))
        self.assertEqual(settle.released, D("1.50"))
        self.assertEqual(settle.excess, D("0.00"))
        self.assertEqual(settle.balance.as_dict()["available"], "4.50")
        self.assertEqual(log[-1].balance.as_dict()["available"], "7.50")

    def test_snapshot_is_immutable_copy(self) -> None:
        ledger = CostLedger("10.00")
        snap = ledger.snapshot()
        ledger.reserve("a", "1.00")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))


if __name__ == "__main__":
    unittest.main()
