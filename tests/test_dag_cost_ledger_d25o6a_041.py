import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_041 import DagCostLedger, LedgerError


class ReconcileMixin:
    def assertReconciles(self, ledger):
        report = ledger.reconcile()
        self.assertTrue(report.balanced)
        return report


class TestCentRounding(ReconcileMixin, unittest.TestCase):
    def test_cap_rounds_half_up_to_cents(self):
        self.assertEqual(DagCostLedger("10.005").snapshot().cap, Decimal("10.01"))

    def test_below_half_cent_rounds_down(self):
        self.assertEqual(DagCostLedger("10.004").snapshot().cap, Decimal("10.00"))

    def test_amount_rounds_half_up(self):
        ledger = DagCostLedger("100")
        self.assertEqual(ledger.reserve("a", "1.115"), Decimal("1.12"))

    def test_decimal_and_int_inputs_accepted(self):
        ledger = DagCostLedger(Decimal("50"))
        self.assertEqual(ledger.reserve("a", 7), Decimal("7.00"))
        self.assertEqual(str(ledger.snapshot().available), "43.00")

    def test_decimal_sum_is_exact(self):
        # 0.1 + 0.2 is inexact in float; the ledger must still total exactly.
        ledger = DagCostLedger("1.00")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.70"))

    def test_float_amount_rejected(self):
        ledger = DagCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            DagCostLedger(10.0)

    def test_non_finite_rejected(self):
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")

    def test_invalid_decimal_string_rejected(self):
        with self.assertRaises(LedgerError):
            DagCostLedger("ten")


class TestPartialRefunds(ReconcileMixin, unittest.TestCase):
    def test_charge_below_hold_releases_remainder(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.settle("a", "2.50"), Decimal("2.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("7.50"))
        report = self.assertReconciles(ledger)
        self.assertEqual(report.released, Decimal("1.50"))
        self.assertEqual(report.excess, Decimal("0.00"))

    def test_charge_exactly_at_hold_releases_nothing(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("6.00"))
        report = self.assertReconciles(ledger)
        self.assertEqual(report.released, Decimal("0.00"))

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")  # open hold of another step; free = 3.00
        ledger.settle("a", "5.00")   # excess 1.00 covered by free budget
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("5.00"))
        self.assertEqual(snap.reserved, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("2.00"))
        report = self.assertReconciles(ledger)
        self.assertEqual(report.excess, Decimal("1.00"))
        self.assertEqual(report.released, Decimal("0.00"))
        self.assertEqual(report.on_hold, Decimal("3.00"))

    def test_release_closes_hold_without_charge(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.release("a"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(self.assertReconciles(ledger).released, Decimal("4.00"))

    def test_open_hold_reconciles(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        report = self.assertReconciles(ledger)
        self.assertEqual(report.on_hold, Decimal("4.00"))
        self.assertEqual(report.holds, Decimal("4.00"))

    def test_reconciles_after_mixed_steps(self):
        ledger = DagCostLedger("20.00")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "5.00")
        ledger.reserve("c", "5.00")
        ledger.settle("a", "3.33")   # below
        self.assertReconciles(ledger)
        ledger.settle("b", "5.00")   # exact
        self.assertReconciles(ledger)
        ledger.settle("c", "6.00")   # above: excess 1.00, free = 20-8.33 = 11.67 ok
        self.assertReconciles(ledger)
        ledger.reserve("d", "1.00")
        self.assertReconciles(ledger)
        ledger.release("d")
        report = self.assertReconciles(ledger)
        self.assertEqual(report.settled, Decimal("14.33"))
        self.assertEqual(report.excess, Decimal("1.00"))
        self.assertEqual(report.released, Decimal("1.67") + Decimal("1.00"))


class TestBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_reservation_over_cap_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertReconciles(ledger)

    def test_reservation_exactly_at_cap_allowed(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_reservation_counts_settled_spend(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5.00")
        self.assertReconciles(ledger)

    def test_charge_above_hold_refused_when_free_budget_insufficient(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # free budget for a's excess = 10 - 5 = 5
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")  # charge 5.01 > free 5.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 2)
        self.assertEqual(self.assertReconciles(ledger).excess, Decimal("0.00"))
        # The step stays open and can still be settled within budget.
        ledger.settle("a", "5.00")
        report = self.assertReconciles(ledger)
        self.assertEqual(report.excess, Decimal("1.00"))

    def test_charge_above_hold_exactly_at_free_budget_accepted(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        ledger.settle("a", "5.00")  # excess 1.00 == free 1.00
        snap = ledger.snapshot()
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_settled_charges_reduce_free_budget_for_excess(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        ledger.reserve("b", "2.00")
        ledger.reserve("c", "6.00")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "2.01")  # free = 10 - 6 - 2 = 2.00 < charge 2.01
        ledger.settle("b", "2.00")
        self.assertReconciles(ledger)

    def test_negative_cap_rejected(self):
        with self.assertRaises(LedgerError):
            DagCostLedger("-0.01")

    def test_negative_amounts_rejected(self):
        ledger = DagCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")
        # Failed settle must not change the hold.
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertReconciles(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_rejected(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertReconciles(ledger)

    def test_duplicate_reservation_after_settle_rejected(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertReconciles(ledger)

    def test_settle_unreserved_step_rejected(self):
        ledger = DagCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_settle_twice_rejected(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0.50")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))
        self.assertReconciles(ledger)

    def test_settle_after_release_rejected(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertReconciles(ledger)

    def test_release_unreserved_or_twice_rejected(self):
        ledger = DagCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_blank_step_id_rejected(self):
        ledger = DagCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve(None, "1.00")


class TestSnapshotAndAudit(ReconcileMixin, unittest.TestCase):
    def test_snapshot_as_dict_is_deterministic_strings(self):
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_complete(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "5.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].excess, Decimal("1.00"))
        self.assertEqual(log[2].reserved_after, Decimal("3.00"))  # b still on hold
        self.assertEqual(log[2].settled_after, Decimal("5.00"))
        self.assertEqual(log[3].released, Decimal("3.00"))
        self.assertEqual(log[3].as_dict()["action"], "release")

    def test_audit_log_is_read_only_copy(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_deterministic_replay(self):
        def run():
            ledger = DagCostLedger("10.00")
            ledger.reserve("a", "3.33")
            ledger.reserve("b", "3.33")
            ledger.settle("a", "3.34")
            ledger.release("b")
            return ledger.snapshot().as_dict(), [e.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
