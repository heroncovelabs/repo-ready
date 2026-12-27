import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_092 import (
    CostLedger,
    LedgerError,
    to_cents,
)


class _Base(unittest.TestCase):
    def assertBalanced(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)


class TestCentRounding(unittest.TestCase):
    def test_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))

    def test_below_half_cent_rounds_down(self) -> None:
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.234"), Decimal("1.23"))

    def test_int_and_decimal_inputs(self) -> None:
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("7.5")), Decimal("7.50"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(1.5)

    def test_bool_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(True)

    def test_non_numeric_string_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("abc")

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("NaN")
        with self.assertRaises(LedgerError):
            to_cents("Infinity")

    def test_rounded_hold_is_recorded_in_cents(self) -> None:
        ledger = CostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.01"))


class TestNegativeSignChecks(_Base):
    """-0.004 must be refused before rounding would make it -0.00."""

    def test_negative_cap_small_refused(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-0.004")

    def test_negative_cap_refused(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger(Decimal("-1"))

    def test_negative_hold_small_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.audit_log(), ())

    def test_negative_charge_small_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_negative_zero_string_is_zero(self) -> None:
        self.assertEqual(to_cents("-0"), Decimal("0.00"))
        self.assertTrue(to_cents("-0").is_zero())


class TestBalanceAndReconciliation(_Base):
    def test_charged_below_hold_refunds_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertBalanced(ledger)
        ledger.settle("a", "2.50")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("7.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, Decimal("1.50"))
        self.assertEqual(rec.excess, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_charged_exactly_at_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        rec = ledger.reconcile()
        self.assertEqual(rec.released, Decimal("0.00"))
        self.assertEqual(rec.settled, Decimal("4.00"))
        self.assertBalanced(ledger)

    def test_charged_above_hold_accepted_when_free_budget_covers(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "6.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("6.00"))
        self.assertEqual(snap.available, Decimal("4.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, Decimal("2.00"))
        self.assertEqual(rec.holds, Decimal("4.00"))
        self.assertEqual(rec.holds + rec.excess, rec.settled + rec.released + rec.on_hold)
        self.assertBalanced(ledger)

    def test_released_step_reconciles(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.release("a")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, Decimal("3.00"))
        self.assertBalanced(ledger)

    def test_still_open_hold_reconciles(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("5.00"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.reconcile().on_hold, Decimal("5.00"))
        self.assertBalanced(ledger)

    def test_mixed_steps_reconcile_after_each_step(self) -> None:
        ledger = CostLedger("20.00")
        ledger.reserve("below", "5.00")
        self.assertBalanced(ledger)
        ledger.reserve("exact", "4.00")
        self.assertBalanced(ledger)
        ledger.reserve("above", "3.00")
        self.assertBalanced(ledger)
        ledger.settle("below", "1.25")
        self.assertBalanced(ledger)
        ledger.settle("exact", "4.00")
        self.assertBalanced(ledger)
        ledger.settle("above", "4.50")
        self.assertBalanced(ledger)
        ledger.reserve("released", "2.00")
        ledger.release("released")
        self.assertBalanced(ledger)
        ledger.reserve("open", "1.00")
        self.assertBalanced(ledger)
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("9.75"))
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("9.25"))


class TestOverBudget(_Base):
    def test_reservation_over_cap_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertBalanced(ledger)

    def test_reservation_exactly_fills_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_reservation_counts_settled_spend(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5.00")
        self.assertBalanced(ledger)

    def test_excess_over_free_budget_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        # free = 10 - 7 = 3; excess 3.01 must be refused
        with self.assertRaises(LedgerError):
            ledger.settle("a", "7.01")
        # state unchanged, still open
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertBalanced(ledger)
        ledger.settle("a", "7.00")
        self.assertBalanced(ledger)

    def test_excess_exactly_free_budget_accepted(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "7.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_over_cap_by_half_cent_rounding_refused(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")  # rounds to 1.01 > cap
        self.assertEqual(ledger.snapshot().available, Decimal("1.00"))


class TestInvalidTransitions(_Base):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_settle_unreserved_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log(), ())

    def test_settle_twice_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_release_after_settle_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_release_unreserved_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_release_twice_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_blank_step_id_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve(None, "1.00")  # type: ignore[arg-type]


class TestSnapshotAndAudit(unittest.TestCase):
    def test_snapshot_is_deterministic(self) -> None:
        def build() -> dict:
            ledger = CostLedger("10.00")
            ledger.reserve("a", "3.00")
            ledger.settle("a", "2.00")
            ledger.reserve("b", "1.00")
            return ledger.snapshot().as_dict()

        self.assertEqual(build(), build())
        self.assertEqual(
            build(),
            {"cap": "10.00", "reserved": "1.00", "settled": "2.00", "available": "7.00"},
        )

    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.00")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].released, Decimal("2.00"))
        self.assertEqual(log[2].excess, Decimal("0.00"))

    def test_audit_records_excess(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "2.50")
        entry = ledger.audit_log()[-1]
        self.assertEqual(entry.excess, Decimal("1.50"))
        self.assertEqual(entry.released, Decimal("0.00"))

    def test_refused_operations_not_logged(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.50")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log()), 1)


if __name__ == "__main__":
    unittest.main()
