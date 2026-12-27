import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_029 import CostLedger, LedgerError, to_cents


D = Decimal


class _Base(unittest.TestCase):
    def assertBalanced(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)
        self.assertEqual(rec.holds + rec.excess, rec.settled + rec.released + rec.reserved)


class TestDecimalArithmetic(_Base):
    def test_snapshot_uses_decimal_and_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2.5")
        snap = ledger.snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)
        self.assertEqual(snap.cap, D("10.00"))
        self.assertEqual(snap.reserved, D("2.50"))
        self.assertEqual(snap.available, D("7.50"))

    def test_exact_cent_rounding_half_up(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents("1.005"), D("1.01"))
        self.assertEqual(to_cents("2.675"), D("2.68"))
        self.assertEqual(to_cents(7), D("7.00"))

    def test_rounding_applies_on_reserve_and_settle(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.333")  # -> 0.33
        self.assertEqual(ledger.snapshot().reserved, D("0.33"))
        ledger.settle("a", "0.335")  # -> 0.34, above hold by 0.01
        self.assertEqual(ledger.snapshot().settled, D("0.34"))
        self.assertEqual(ledger.reconcile().excess, D("0.01"))
        self.assertBalanced(ledger)

    def test_no_float_precision_drift(self) -> None:
        ledger = CostLedger("100")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertEqual(ledger.snapshot().available, D("99.00"))
        self.assertBalanced(ledger)

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger(10.0)
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", True)

    def test_invalid_decimal_strings_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in ("abc", "NaN", "Infinity", ""):
            with self.assertRaises(LedgerError, msg=bad):
                ledger.reserve("a", bad)

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestBudgetCap(_Base):
    def test_reserve_up_to_cap_is_allowed(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_over_budget_reservation_refused(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertBalanced(ledger)

    def test_reservation_refused_when_settled_spend_consumes_budget(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-0.01")


class TestSettlement(_Base):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        self.assertBalanced(ledger)
        snap = ledger.settle("a", "2.50")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("2.50"))
        self.assertEqual(snap.available, D("7.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, D("1.50"))
        self.assertEqual(rec.excess, D("0.00"))
        self.assertBalanced(ledger)
        self.assertEqual(ledger.step_state("a"), "settled")

    def test_charge_exactly_at_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("4.00"))
        self.assertEqual(snap.available, D("6.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, D("0.00"))
        self.assertEqual(rec.excess, D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "1.00")
        self.assertBalanced(ledger)
        # free budget now: 10 - 5 = 5, excess 1.50 fits
        snap = ledger.settle("a", "5.50")
        self.assertEqual(snap.settled, D("5.50"))
        self.assertEqual(snap.reserved, D("1.00"))
        self.assertEqual(snap.available, D("3.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, D("1.50"))
        self.assertEqual(rec.released, D("0.00"))
        self.assertEqual(rec.holds, D("5.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_without_free_budget(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        # free budget now: 10 - 4 - 5 = 1; excess 1.01 does not fit
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertBalanced(ledger)

    def test_excess_boundary_is_inclusive(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        # free budget now: 10 - 4 - 5 = 1
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")  # excess 1.01 > 1.00
        self.assertBalanced(ledger)
        ledger.settle("a", "5.00")  # excess 1.00 == free 1.00
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_exactly_fills_budget(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        ledger.settle("a", "5.00")  # excess 1.00, free 5.00 covers it
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_excess_refusal_leaves_no_partial_state(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "9.00")
        before = ledger.snapshot()
        log_len = len(ledger.audit_log)
        # free budget now: 10 - 9 = 1; excess 10.01 does not fit
        with self.assertRaises(LedgerError):
            ledger.settle("a", "19.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), log_len)
        self.assertBalanced(ledger)


class TestRelease(_Base):
    def test_release_returns_whole_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        self.assertBalanced(ledger)
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, D("2.00"))
        self.assertEqual(snap.available, D("8.00"))
        self.assertEqual(ledger.step_state("a"), "released")
        rec = ledger.reconcile()
        self.assertEqual(rec.released, D("3.00"))
        self.assertBalanced(ledger)

    def test_release_then_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertBalanced(ledger)

    def test_still_open_steps_reconcile(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.reserve("b", "2.00")
        rec = ledger.reconcile()
        self.assertEqual(rec.reserved, D("3.00"))
        self.assertEqual(rec.holds, D("3.00"))
        self.assertBalanced(ledger)


class TestInvalidTransitions(_Base):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertBalanced(ledger)

    def test_duplicate_reservation_refused_after_settlement(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.10")
        self.assertBalanced(ledger)

    def test_duplicate_reservation_refused_after_release(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.10")
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(len(ledger.audit_log), 0)

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertBalanced(ledger)

    def test_release_unreserved_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_release_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_invalid_step_id_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.assertRaises(LedgerError, msg=repr(bad)):
                ledger.reserve(bad, "1.00")


class TestSnapshotAndAudit(_Base):
    def test_snapshot_as_dict_is_deterministic(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_complete(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "2.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].refund, D("2.00"))
        self.assertEqual(log[2].excess, D("0.00"))
        self.assertEqual(log[3].amount, D("3.00"))
        self.assertEqual(log[-1].available, D("8.00"))
        self.assertBalanced(ledger)

    def test_audit_records_excess_on_settle(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.50")
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.excess, D("0.50"))
        self.assertEqual(entry.refund, D("0.00"))
        self.assertEqual(entry.available, D("5.50"))

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
