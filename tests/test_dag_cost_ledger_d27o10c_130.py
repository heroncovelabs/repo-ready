import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_130 import (
    CostLedger,
    CostLedgerError,
    to_cents,
)

D = Decimal


class _Base(unittest.TestCase):
    def ledger(self, cap="100.00") -> CostLedger:
        return CostLedger(D(cap))

    def assertReconciles(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced)


class TestRounding(_Base):
    def test_half_up_to_cents_for_hold(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.005"))
        self.assertEqual(ledger.hold("a").amount, D("1.01"))

    def test_rounds_down_below_half(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.004"))
        self.assertEqual(ledger.hold("a").amount, D("1.00"))

    def test_charge_rounds_half_up_before_comparison(self):
        ledger = self.ledger()
        ledger.reserve("a", D("2.00"))
        snap = ledger.settle("a", D("1.995"))  # -> 2.00, exactly at hold
        self.assertEqual(snap.settled, D("2.00"))
        self.assertEqual(snap.available, D("98.00"))
        self.assertReconciles(ledger)

    def test_int_amounts_are_exact(self):
        ledger = self.ledger("10")
        ledger.reserve("a", 3)
        self.assertEqual(ledger.snapshot().reserved, D("3.00"))

    def test_float_rejected(self):
        ledger = self.ledger()
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(CostLedgerError):
            CostLedger(100.0)

    def test_str_and_bool_rejected(self):
        with self.assertRaises(CostLedgerError):
            to_cents("1.00")
        with self.assertRaises(CostLedgerError):
            to_cents(True)

    def test_non_finite_rejected(self):
        for bad in (D("NaN"), D("Infinity"), D("-Infinity")):
            with self.assertRaises(CostLedgerError):
                to_cents(bad)


class TestNegativeSignBeforeRounding(_Base):
    """-0.004 rounds to -0.00, which is not below zero, so the sign must be
    checked on the raw value."""

    def test_negative_cap_rejected(self):
        with self.assertRaises(CostLedgerError):
            CostLedger(D("-0.004"))

    def test_negative_hold_rejected(self):
        ledger = self.ledger()
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", D("-0.004"))
        self.assertIsNone(ledger.hold("a"))
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_rejected(self):
        ledger = self.ledger()
        ledger.reserve("a", D("5.00"))
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", D("-0.004"))
        self.assertEqual(ledger.hold("a").state, "open")
        self.assertReconciles(ledger)

    def test_negative_whole_amount_rejected(self):
        with self.assertRaises(CostLedgerError):
            to_cents(D("-1"))

    def test_zero_cap_is_allowed(self):
        ledger = self.ledger("0")
        self.assertEqual(ledger.snapshot().available, D("0.00"))


class TestOverBudgetRefusal(_Base):
    def test_hold_over_cap_refused(self):
        ledger = self.ledger("10.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", D("10.01"))
        self.assertIsNone(ledger.hold("a"))

    def test_second_hold_over_remaining_refused(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", D("7.00"))
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", D("3.01"))
        self.assertIsNone(ledger.hold("b"))
        self.assertEqual(ledger.snapshot().available, D("3.00"))
        self.assertReconciles(ledger)

    def test_hold_exactly_at_available_allowed(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", D("7.00"))
        snap = ledger.reserve("b", D("3.00"))
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciles(ledger)

    def test_settled_charges_count_against_cap(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", D("6.00"))
        ledger.settle("a", D("6.00"))
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", D("4.01"))
        ledger.reserve("b", D("4.00"))
        self.assertReconciles(ledger)

    def test_refused_reserve_leaves_no_audit_entry(self):
        ledger = self.ledger("1.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", D("2.00"))
        self.assertEqual(ledger.audit_log, ())


class TestSettlementAndReconciliation(_Base):
    """Reconcile after every kind of step: charged below, exactly at, and above
    its hold, released, and still open."""

    def test_charged_below_hold_refunds_remainder(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", D("8.00"))
        snap = ledger.settle("a", D("5.25"))
        self.assertEqual(snap.settled, D("5.25"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("14.75"))
        rec = ledger.reconcile()
        self.assertEqual(rec.holds, D("8.00"))
        self.assertEqual(rec.settled, D("5.25"))
        self.assertEqual(rec.released, D("2.75"))
        self.assertEqual(rec.still_open, D("0.00"))

    def test_charged_exactly_at_hold(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", D("8.00"))
        snap = ledger.settle("a", D("8.00"))
        self.assertEqual(snap.settled, D("8.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, D("0.00"))
        self.assertTrue(rec.balanced)

    def test_charged_above_hold_refused_and_reconciles(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", D("8.00"))
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", D("8.01"))
        self.assertEqual(ledger.hold("a").state, "open")
        self.assertEqual(ledger.snapshot().reserved, D("8.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.still_open, D("8.00"))
        self.assertTrue(rec.balanced)

    def test_full_release(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", D("8.00"))
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("20.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, D("8.00"))
        self.assertEqual(rec.settled, D("0.00"))
        self.assertTrue(rec.balanced)

    def test_still_open_counts_as_reserved(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", D("8.00"))
        ledger.reserve("b", D("4.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.still_open, D("12.00"))
        self.assertEqual(rec.holds, D("12.00"))
        self.assertTrue(rec.balanced)

    def test_mixed_workflow_reconciles_after_every_step(self):
        ledger = self.ledger("50.00")
        steps = [
            ("reserve", "a", "10.00"),
            ("reserve", "b", "10.00"),
            ("reserve", "c", "10.00"),
            ("settle", "a", "4.00"),  # below
            ("settle", "b", "10.00"),  # exact
            ("release", "c", None),  # released
            ("reserve", "d", "5.00"),  # still open
        ]
        for action, step, amount in steps:
            if action == "reserve":
                ledger.reserve(step, D(amount))
            elif action == "settle":
                ledger.settle(step, D(amount))
            else:
                ledger.release(step)
            self.assertReconciles(ledger)
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("14.00"))
        self.assertEqual(snap.reserved, D("5.00"))
        self.assertEqual(snap.available, D("31.00"))

    def test_reconcile_detects_tampered_record(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", D("8.00"))
        ledger.settle("a", D("5.00"))
        ledger.hold("a").charged = D("6.00")  # break the identity on purpose
        with self.assertRaises(CostLedgerError):
            ledger.reconcile()


class TestInvalidTransitions(_Base):
    def test_settle_unreserved_step(self):
        ledger = self.ledger()
        with self.assertRaises(CostLedgerError):
            ledger.settle("ghost", D("1.00"))

    def test_release_unreserved_step(self):
        ledger = self.ledger()
        with self.assertRaises(CostLedgerError):
            ledger.release("ghost")

    def test_duplicate_reservation_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", D("1.00"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_duplicate_reservation_after_settlement_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        ledger.settle("a", D("1.00"))
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", D("0.50"))

    def test_double_settle_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        ledger.settle("a", D("0.50"))
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", D("0.50"))
        self.assertReconciles(ledger)

    def test_settle_after_release_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        ledger.release("a")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", D("0.00"))

    def test_release_after_settle_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        ledger.settle("a", D("1.00"))
        with self.assertRaises(CostLedgerError):
            ledger.release("a")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))

    def test_double_release_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        ledger.release("a")
        with self.assertRaises(CostLedgerError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_blank_step_id_refused(self):
        ledger = self.ledger()
        for bad in ("", "   ", None, 3):
            with self.assertRaises(CostLedgerError):
                ledger.reserve(bad, D("1.00"))


class TestSnapshotAndAudit(_Base):
    def test_snapshot_fields_and_dict(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", D("2.50"))
        ledger.settle("a", D("1.00"))
        ledger.reserve("b", D("3.00"))
        snap = ledger.snapshot()
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "3.00", "settled": "1.00", "available": "6.00"},
        )

    def test_audit_log_is_ordered_and_deterministic(self):
        def run():
            ledger = self.ledger("10.00")
            ledger.reserve("a", D("2.50"))
            ledger.settle("a", D("1.00"))
            ledger.reserve("b", D("3.00"))
            ledger.release("b")
            return ledger.audit_log

        first, second = run(), run()
        self.assertEqual(first, second)
        self.assertEqual([e.sequence for e in first], [1, 2, 3, 4])
        self.assertEqual([e.action for e in first], ["reserve", "settle", "reserve", "release"])
        self.assertEqual([e.step_id for e in first], ["a", "a", "b", "b"])
        self.assertEqual(first[1].available, D("9.00"))
        self.assertEqual(first[3].available, D("9.00"))
        self.assertEqual(first[3].reserved, D("0.00"))

    def test_audit_log_is_not_mutable_from_outside(self):
        ledger = self.ledger()
        ledger.reserve("a", D("1.00"))
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_cap_has_cent_precision(self):
        self.assertEqual(self.ledger("100").snapshot().cap, D("100.00"))
        self.assertEqual(self.ledger("0.005").snapshot().cap, D("0.01"))


if __name__ == "__main__":
    unittest.main()
