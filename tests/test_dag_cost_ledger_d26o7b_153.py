import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_153 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    LedgerError,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class ReconcileMixin:
    def assertBalanced(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, f"lhs={rec.lhs} rhs={rec.rhs}")
        self.assertEqual(rec.lhs, rec.rhs)


class TestBalances(ReconcileMixin, unittest.TestCase):
    def test_initial_snapshot_is_cap_only(self):
        ledger = CostLedger(D("100.00"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(cap=D("100.00"), reserved=D("0.00"), settled=D("0.00"), available=D("100.00")),
        )
        self.assertBalanced(ledger)

    def test_reserve_reduces_available(self):
        ledger = CostLedger(D("100.00"))
        snap = ledger.reserve("a", D("30.00"))
        self.assertEqual(snap.reserved, D("30.00"))
        self.assertEqual(snap.available, D("70.00"))
        self.assertBalanced(ledger)

    def test_settle_below_hold_releases_remainder(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("30.00"))
        snap = ledger.settle("a", D("12.50"))
        self.assertEqual(snap.settled, D("12.50"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("87.50"))
        self.assertEqual(ledger.reconcile().released, D("17.50"))
        self.assertBalanced(ledger)

    def test_settle_exactly_at_hold(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("30.00"))
        snap = ledger.settle("a", D("30.00"))
        self.assertEqual(snap.settled, D("30.00"))
        self.assertEqual(snap.available, D("70.00"))
        self.assertEqual(ledger.reconcile().released, D("0.00"))
        self.assertEqual(ledger.reconcile().excess, D("0.00"))
        self.assertBalanced(ledger)

    def test_settle_above_hold_within_free_budget_counts_excess(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("30.00"))
        snap = ledger.settle("a", D("45.00"))
        self.assertEqual(snap.settled, D("45.00"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("55.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, D("15.00"))
        self.assertEqual(rec.released, D("0.00"))
        self.assertEqual(rec.lhs, D("45.00"))
        self.assertEqual(rec.rhs, D("45.00"))
        self.assertBalanced(ledger)

    def test_settle_above_hold_exactly_filling_budget_is_accepted(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("60.00"))
        ledger.reserve("b", D("30.00"))  # free budget 10.00
        ledger.settle("a", D("70.00"))  # excess 10.00 exactly fills it
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertEqual(ledger.reconcile().excess, D("10.00"))
        self.assertBalanced(ledger)

    def test_settle_above_hold_beyond_free_budget_refused(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("60.00"))
        ledger.reserve("b", D("30.00"))  # free budget 10.00
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("70.01"))
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)

    def test_release_books_whole_hold(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("25.00"))
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("100.00"))
        self.assertEqual(ledger.reconcile().released, D("25.00"))
        self.assertBalanced(ledger)

    def test_mixed_steps_reconcile_after_each_step(self):
        ledger = CostLedger(D("200.00"))
        steps = [
            ("reserve", "below", D("50.00")),
            ("reserve", "at", D("40.00")),
            ("reserve", "above", D("30.00")),
            ("reserve", "released", D("20.00")),
            ("reserve", "open", D("10.00")),
        ]
        for action, step, amount in steps:
            ledger.reserve(step, amount)
            self.assertBalanced(ledger)
        ledger.settle("below", D("20.00"))
        self.assertBalanced(ledger)
        ledger.settle("at", D("40.00"))
        self.assertBalanced(ledger)
        ledger.settle("above", D("35.00"))
        self.assertBalanced(ledger)
        ledger.release("released")
        self.assertBalanced(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.reserved, D("10.00"))  # still open
        self.assertEqual(rec.excess, D("5.00"))
        self.assertEqual(rec.released, D("30.00") + D("20.00"))
        self.assertEqual(rec.settled, D("95.00"))
        self.assertEqual(rec.lhs, rec.rhs)


class TestCentRounding(ReconcileMixin, unittest.TestCase):
    def test_amounts_quantize_half_up_to_cents(self):
        ledger = CostLedger(D("10.005"))
        self.assertEqual(ledger.workflow_cap_usd, D("10.01"))
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.snapshot().reserved, D("1.01"))
        ledger.settle("a", "0.004")
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertEqual(ledger.reconcile().released, D("1.01"))
        self.assertBalanced(ledger)

    def test_int_and_str_inputs_are_exact(self):
        ledger = CostLedger(100)
        ledger.reserve("a", "0.10")
        ledger.reserve("b", 0)
        ledger.settle("a", "0.30")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("0.30"))
        self.assertEqual(snap.available, D("99.70"))
        self.assertEqual(snap.settled, D("0.30"))
        self.assertBalanced(ledger)

    def test_float_amount_rejected(self):
        ledger = CostLedger(D("10.00"))
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            CostLedger(10.0)

    def test_non_finite_rejected(self):
        ledger = CostLedger(D("10.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")

    def test_bool_rejected(self):
        ledger = CostLedger(D("10.00"))
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestRefusals(ReconcileMixin, unittest.TestCase):
    def test_over_commit_refused(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("60.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("b", D("40.01"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])
        self.assertBalanced(ledger)

    def test_reserve_exactly_to_cap_allowed(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("100.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_negative_reservation_rejected(self):
        ledger = CostLedger(D("100.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-0.01"))
        self.assertEqual(ledger.audit_log(), ())

    def test_negative_charge_rejected(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("5.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("-1.00"))
        self.assertBalanced(ledger)

    def test_negative_cap_rejected(self):
        with self.assertRaises(LedgerError):
            CostLedger(D("-1.00"))

    def test_duplicate_reservation_rejected(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("10.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("10.00"))
        self.assertEqual(ledger.snapshot().reserved, D("10.00"))
        self.assertBalanced(ledger)

    def test_reusing_settled_step_id_rejected(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("10.00"))
        ledger.settle("a", D("10.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("1.00"))
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_rejected(self):
        ledger = CostLedger(D("100.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", D("1.00"))
        self.assertEqual(ledger.audit_log(), ())

    def test_double_settle_rejected(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("10.00"))
        ledger.settle("a", D("4.00"))
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("4.00"))
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)

    def test_release_after_settle_rejected(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("10.00"))
        ledger.settle("a", D("4.00"))
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_settle_after_release_rejected(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("10.00"))
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("1.00"))
        self.assertBalanced(ledger)

    def test_release_unreserved_rejected(self):
        ledger = CostLedger(D("100.00"))
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_empty_step_id_rejected(self):
        ledger = CostLedger(D("100.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("", D("1.00"))


class TestAuditLog(unittest.TestCase):
    def test_entries_ordered_and_snapshots_recorded(self):
        ledger = CostLedger(D("100.00"))
        ledger.reserve("a", D("30.00"))
        ledger.reserve("b", D("20.00"))
        ledger.settle("a", D("25.00"))
        ledger.release("b")
        log = ledger.audit_log()
        self.assertTrue(all(isinstance(e, AuditEntry) for e in log))
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual([e.amount for e in log], [D("30.00"), D("20.00"), D("25.00"), D("20.00")])
        self.assertEqual(log[-1].balance_after, ledger.snapshot())
        self.assertEqual(log[0].balance_after.available, D("70.00"))

    def test_refused_operations_not_logged(self):
        ledger = CostLedger(D("10.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("11.00"))
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("1.00"))
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_immutable_copy(self):
        ledger = CostLedger(D("10.00"))
        ledger.reserve("a", D("1.00"))
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_identical_sequences_are_deterministic(self):
        def run():
            ledger = CostLedger(D("50.00"))
            ledger.reserve("x", "10.10")
            ledger.settle("x", "12.345")
            ledger.reserve("y", "5.00")
            ledger.release("y")
            return ledger.snapshot(), ledger.audit_log(), ledger.reconcile()

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
