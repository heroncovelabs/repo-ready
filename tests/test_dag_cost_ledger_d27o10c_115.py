import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_115 import (
    AmountError,
    BudgetExceededError,
    DagCostLedger,
    ReconciliationError,
    TransitionError,
    quantize_cents,
)

D = Decimal


class ReconcileMixin:
    def assertReconciles(self, ledger: DagCostLedger) -> None:
        totals = ledger.reconcile()  # raises ReconciliationError if unbalanced
        self.assertEqual(
            D(totals["granted"]),
            D(totals["settled"]) + D(totals["released"]) + D(totals["on_hold"]),
        )


class TestBalancesAndDecimal(ReconcileMixin, unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = DagCostLedger("100")
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "seq": "0", "cap": "100.00", "reserved": "0.00",
            "settled": "0.00", "available": "100.00",
        })
        self.assertReconciles(ledger)

    def test_reserve_then_settle_full_hold(self) -> None:
        ledger = DagCostLedger(D("10.00"))
        ledger.reserve("a", D("4.00"))
        self.assertEqual(ledger.reserved, D("4.00"))
        self.assertEqual(ledger.available, D("6.00"))
        ledger.settle("a", D("4.00"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.settled, D("4.00"))
        self.assertEqual(ledger.available, D("6.00"))
        self.assertReconciles(ledger)

    def test_decimal_has_no_float_drift(self) -> None:
        ledger = DagCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.reserved, D("1.00"))
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciles(ledger)


class TestExactCentRounding(ReconcileMixin, unittest.TestCase):
    def test_half_up_to_cents(self) -> None:
        self.assertEqual(quantize_cents("0.005"), D("0.01"))
        self.assertEqual(quantize_cents("1.005"), D("1.01"))
        self.assertEqual(quantize_cents("2.994"), D("2.99"))

    def test_small_positive_rounds_to_zero_cents(self) -> None:
        self.assertEqual(quantize_cents("0.004"), D("0.00"))

    def test_cap_is_rounded_to_cents(self) -> None:
        self.assertEqual(DagCostLedger("9.999").cap, D("10.00"))

    def test_hold_is_rounded_to_cents(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.reserved, D("1.01"))
        self.assertReconciles(ledger)

    def test_charge_is_rounded_to_cents_and_remainder_released(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.005")  # -> 1.01 settled, 0.99 released
        self.assertEqual(ledger.settled, D("1.01"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.available, D("8.99"))
        self.assertReconciles(ledger)

    def test_negative_zero_is_normalised(self) -> None:
        q = quantize_cents(D("-0"))
        self.assertEqual(str(q), "0.00")


class TestNegativeAmountsCheckedBeforeRounding(ReconcileMixin, unittest.TestCase):
    def test_negative_cap_minus_0_004_rejected(self) -> None:
        with self.assertRaises(AmountError):
            DagCostLedger("-0.004")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(AmountError):
            DagCostLedger("-1")

    def test_negative_hold_minus_0_004_rejected(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(AmountError):
            ledger.reserve("a", D("-0.004"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_minus_0_004_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(AmountError):
            ledger.settle("a", D("-0.004"))
        # still open, nothing changed
        self.assertEqual(ledger.reserved, D("1.00"))
        self.assertEqual(ledger.settled, D("0.00"))
        self.assertReconciles(ledger)

    def test_negative_charge_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(AmountError):
            ledger.settle("a", "-1.00")

    def test_negative_release_would_not_exist(self) -> None:
        # release takes no amount; the hold itself is always non-negative
        ledger = DagCostLedger("10")
        ledger.reserve("a", "0")
        ledger.release("a")
        self.assertReconciles(ledger)

    def test_float_rejected(self) -> None:
        with self.assertRaises(AmountError):
            DagCostLedger(10.5)
        ledger = DagCostLedger("10")
        with self.assertRaises(AmountError):
            ledger.reserve("a", 0.1)

    def test_non_finite_and_garbage_rejected(self) -> None:
        for bad in ("NaN", "Infinity", "abc", ""):
            with self.assertRaises(AmountError):
                quantize_cents(bad)


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_hold_beyond_available_refused(self) -> None:
        ledger = DagCostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")
        self.assertEqual(ledger.reserved, D("3.00"))
        self.assertReconciles(ledger)

    def test_hold_exactly_available_allowed(self) -> None:
        ledger = DagCostLedger("5.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciles(ledger)

    def test_hold_refused_after_settlement_uses_settled_spend(self) -> None:
        ledger = DagCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "1.00")  # 4.00 released, 1.00 settled
        ledger.reserve("b", "4.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("c", "0.01")
        self.assertReconciles(ledger)

    def test_charge_above_hold_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        # step still open; nothing settled
        self.assertEqual(ledger.reserved, D("2.00"))
        self.assertEqual(ledger.settled, D("0.00"))
        self.assertEqual(ledger.available, D("8.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_refused_even_with_free_budget(self) -> None:
        ledger = DagCostLedger("100.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "50.00")
        self.assertReconciles(ledger)

    def test_charge_exactly_at_hold(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        self.assertEqual(ledger.settled, D("2.00"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.available, D("8.00"))
        self.assertReconciles(ledger)

    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "0.50")
        self.assertEqual(ledger.settled, D("0.50"))
        self.assertEqual(ledger.available, D("9.50"))
        self.assertEqual(ledger.reconcile()["released"], "1.50")
        self.assertReconciles(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.available, D("10.00"))
        self.assertEqual(ledger.reconcile()["released"], "2.00")
        self.assertReconciles(ledger)

    def test_release_returns_open_hold(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "3.00")
        ledger.release("a")
        self.assertEqual(ledger.reserved, D("3.00"))
        self.assertEqual(ledger.available, D("7.00"))
        self.assertReconciles(ledger)

    def test_still_open_reconciles(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "1.00")
        ledger.settle("b", "0.25")
        self.assertEqual(ledger.reconcile()["on_hold"], "3.00")
        self.assertReconciles(ledger)

    def test_reconcile_detects_corruption(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger._settled += D("0.01")  # simulate a broken invariant
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(TransitionError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.reserved, D("1.00"))
        self.assertReconciles(ledger)

    def test_duplicate_reservation_after_settle_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(TransitionError):
            ledger.reserve("a", "0.50")
        self.assertReconciles(ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        with self.assertRaises(TransitionError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_settle_twice_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(TransitionError):
            ledger.settle("a", "0.00")
        self.assertEqual(ledger.settled, D("1.00"))
        self.assertReconciles(ledger)

    def test_release_after_settle_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(TransitionError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_release_unknown_step_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        with self.assertRaises(TransitionError):
            ledger.release("nope")

    def test_empty_step_id_refused(self) -> None:
        ledger = DagCostLedger("10.00")
        with self.assertRaises(TransitionError):
            ledger.reserve("", "1.00")


class TestSnapshotsAndAudit(ReconcileMixin, unittest.TestCase):
    def test_audit_log_ordered_and_deterministic(self) -> None:
        def run() -> list:
            ledger = DagCostLedger("10.00")
            ledger.reserve("a", "2.00")
            ledger.reserve("b", "3.00")
            ledger.settle("a", "1.50")
            ledger.release("b")
            return [e.as_dict() for e in ledger.audit_log]

        first, second = run(), run()
        self.assertEqual(first, second)
        self.assertEqual([e["seq"] for e in first], ["1", "2", "3", "4"])
        self.assertEqual([e["action"] for e in first], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e["step_id"] for e in first], ["a", "b", "a", "b"])
        self.assertEqual(first[2]["amount"], "1.50")
        self.assertEqual(first[3]["available"], "8.50")

    def test_refused_operations_not_logged(self) -> None:
        ledger = DagCostLedger("1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2.00")
        with self.assertRaises(AmountError):
            ledger.reserve("b", "-0.004")
        self.assertEqual(ledger.audit_log, ())

    def test_snapshot_seq_tracks_log(self) -> None:
        ledger = DagCostLedger("10.00")
        snap = ledger.reserve("a", "1.00")
        self.assertEqual(snap.seq, 1)
        snap = ledger.settle("a", "0.40")
        self.assertEqual(snap.seq, 2)
        self.assertEqual(snap.as_dict(), {
            "seq": "2", "cap": "10.00", "reserved": "0.00",
            "settled": "0.40", "available": "9.60",
        })


if __name__ == "__main__":
    unittest.main()
