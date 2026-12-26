import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_192 import (
    CostLedger,
    InsufficientBudgetError,
    LedgerError,
    quantize_cents,
)


class ReconcileMixin:
    def assertReconciled(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, f"difference {rec.difference}: {rec}")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, rec.reserved)
        self.assertEqual(snap.settled, rec.settled)
        self.assertEqual(snap.available, snap.cap - snap.reserved - snap.settled)
        self.assertGreaterEqual(snap.available, Decimal("0.00"))


class TestCentRounding(unittest.TestCase):
    def test_half_up_rounds_to_cents(self) -> None:
        self.assertEqual(quantize_cents("0.005"), Decimal("0.01"))
        self.assertEqual(quantize_cents("2.675"), Decimal("2.68"))
        self.assertEqual(quantize_cents("1.994"), Decimal("1.99"))

    def test_quantized_result_has_two_places(self) -> None:
        self.assertEqual(str(quantize_cents(3)), "3.00")
        self.assertEqual(str(quantize_cents("0.1")), "0.10")

    def test_no_float_drift(self) -> None:
        ledger = CostLedger("wf", "0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_floats_are_refused(self) -> None:
        with self.assertRaises(LedgerError):
            quantize_cents(0.1)
        with self.assertRaises(LedgerError):
            CostLedger("wf", 10.0)

    def test_non_finite_and_bad_strings_refused(self) -> None:
        with self.assertRaises(LedgerError):
            quantize_cents("NaN")
        with self.assertRaises(LedgerError):
            quantize_cents("Infinity")
        with self.assertRaises(LedgerError):
            quantize_cents("abc")


class TestCapAndSnapshot(ReconcileMixin, unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("wf", "5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "5.00", "reserved": "0.00", "settled": "0.00", "available": "5.00"},
        )
        self.assertReconciled(ledger)

    def test_negative_cap_refused(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("wf", "-1")

    def test_empty_workflow_id_refused(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("", "1")

    def test_snapshot_deterministic(self) -> None:
        a = CostLedger("wf", "10")
        b = CostLedger("wf", "10")
        for ledger in (a, b):
            ledger.reserve("s1", "3.333")
            ledger.settle("s1", "1.10")
        self.assertEqual(a.snapshot().as_dict(), b.snapshot().as_dict())
        self.assertEqual(a.audit_log(), b.audit_log())


class TestSettlementPartialRefund(ReconcileMixin, unittest.TestCase):
    def test_charged_below_hold_refunds_remainder(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "4.00")
        ledger.settle("s1", "1.25")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.available, Decimal("8.75"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, Decimal("2.75"))
        self.assertReconciled(ledger)

    def test_charged_exactly_at_hold(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "4.00")
        ledger.settle("s1", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("0.00"))
        self.assertEqual(ledger.reconcile().excess, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_charged_above_hold_within_free_budget(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "4.00")
        ledger.reserve("s2", "1.00")
        ledger.settle("s1", "5.50")  # excess 1.50, free budget is 5.00
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("5.50"))
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("3.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, Decimal("1.50"))
        self.assertReconciled(ledger)

    def test_charged_above_hold_using_all_free_budget(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "4.00")
        ledger.settle("s1", "10.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_above_hold_beyond_free_budget_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "4.00")
        ledger.reserve("s2", "1.00")
        before = ledger.snapshot()
        with self.assertRaises(InsufficientBudgetError):
            ledger.settle("s1", "9.01")  # excess 5.01 > free 5.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.step_status("s1"), "reserved")
        self.assertReconciled(ledger)

    def test_released_step_reconciles(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "3.00")
        ledger.release("s1")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("3.00"))
        self.assertReconciled(ledger)

    def test_still_open_step_reconciles(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "3.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.00"))
        self.assertReconciled(ledger)

    def test_mixed_steps_reconcile_after_every_step(self) -> None:
        ledger = CostLedger("wf", "20")
        steps = [
            ("reserve", "below", "5.00"),
            ("reserve", "exact", "2.00"),
            ("reserve", "above", "3.00"),
            ("reserve", "released", "1.00"),
            ("reserve", "open", "4.00"),
        ]
        for op, sid, amt in steps:
            getattr(ledger, op)(sid, amt)
            self.assertReconciled(ledger)
        ledger.settle("below", "2.25")
        self.assertReconciled(ledger)
        ledger.settle("exact", "2.00")
        self.assertReconciled(ledger)
        ledger.settle("above", "3.75")
        self.assertReconciled(ledger)
        ledger.release("released")
        self.assertReconciled(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds, Decimal("15.00"))
        self.assertEqual(rec.excess, Decimal("0.75"))
        self.assertEqual(rec.settled, Decimal("8.00"))
        self.assertEqual(rec.released, Decimal("2.75") + Decimal("1.00"))
        self.assertEqual(rec.reserved, Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("20.00") - Decimal("8.00") - Decimal("4.00"))


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_reserve_past_cap_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "7.00")
        with self.assertRaises(InsufficientBudgetError):
            ledger.reserve("s2", "3.01")
        self.assertIsNone(ledger.step_status("s2"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertReconciled(ledger)

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "10.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_settled_spend_counts_against_new_holds(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "6.00")
        ledger.settle("s1", "6.00")
        with self.assertRaises(InsufficientBudgetError):
            ledger.reserve("s2", "4.01")
        ledger.reserve("s2", "4.00")
        self.assertReconciled(ledger)


class TestInvalidInputsAndTransitions(ReconcileMixin, unittest.TestCase):
    def test_negative_reserve_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("s1", "-0.01")
        self.assertIsNone(ledger.step_status("s1"))

    def test_negative_settle_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("s1", "-1.00")
        self.assertEqual(ledger.step_status("s1"), "reserved")
        self.assertReconciled(ledger)

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("s1", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertReconciled(ledger)

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "1.00")
        ledger.settle("s1", "0.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("s1", "1.00")
        self.assertReconciled(ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertReconciled(ledger)

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "2.00")
        ledger.settle("s1", "1.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("s1", "1.00")
        self.assertEqual(ledger.snapshot(), before)
        self.assertReconciled(ledger)

    def test_release_unreserved_step_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_after_release_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "2.00")
        ledger.release("s1")
        with self.assertRaises(LedgerError):
            ledger.settle("s1", "1.00")
        self.assertReconciled(ledger)

    def test_release_twice_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "2.00")
        ledger.release("s1")
        with self.assertRaises(LedgerError):
            ledger.release("s1")
        self.assertReconciled(ledger)

    def test_empty_step_id_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")

    def test_bool_amount_refused(self) -> None:
        ledger = CostLedger("wf", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("s1", True)


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = CostLedger("wf", "10")
        ledger.reserve("s1", "4.00")
        ledger.settle("s1", "1.50")
        ledger.reserve("s2", "2.00")
        ledger.release("s2")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.event, e.step_id) for e in log],
            [("reserve", "s1"), ("settle", "s1"), ("refund", "s1"), ("reserve", "s2"), ("release", "s2")],
        )
        self.assertEqual(log[2].amount, Decimal("2.50"))
        self.assertEqual(log[1].as_dict()["amount"], "1.50")

    def test_rejected_operations_not_logged(self) -> None:
        ledger = CostLedger("wf", "1")
        with self.assertRaises(InsufficientBudgetError):
            ledger.reserve("s1", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("s1", "1.00")
        self.assertEqual(ledger.audit_log(), [])

    def test_audit_log_is_copy(self) -> None:
        ledger = CostLedger("wf", "1")
        ledger.reserve("s1", "0.50")
        ledger.audit_log().clear()
        self.assertEqual(len(ledger.audit_log()), 1)


if __name__ == "__main__":
    unittest.main()
