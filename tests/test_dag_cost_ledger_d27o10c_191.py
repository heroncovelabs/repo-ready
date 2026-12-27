import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_191 import (
    AuditEntry,
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    LedgerError,
    ReconciliationError,
    UnreservedStepError,
)


class LedgerTestCase(unittest.TestCase):
    def ledger(self, cap: object = "100.00") -> CostLedger:
        return CostLedger(cap)

    def assertBalanced(self, ledger: CostLedger) -> None:
        self.assertTrue(ledger.reconcile().balanced)


class TestDecimalState(LedgerTestCase):
    def test_snapshot_fields_are_decimal(self) -> None:
        ledger = self.ledger(10)
        snap = ledger.snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)

    def test_float_amount_is_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            CostLedger(1.5)

    def test_bool_amount_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.ledger().reserve("a", True)

    def test_non_finite_amount_is_rejected(self) -> None:
        ledger = self.ledger()
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_malformed_string_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger().reserve("a", "abc")


class TestExactCentRounding(LedgerTestCase):
    def test_hold_rounds_half_up_to_cent(self) -> None:
        ledger = self.ledger()
        snap = ledger.reserve("a", "1.005")
        self.assertEqual(snap.reserved, Decimal("1.01"))
        self.assertEqual(snap.available, Decimal("98.99"))
        self.assertBalanced(ledger)

    def test_charge_rounds_half_up_to_cent(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "2.00")
        snap = ledger.settle("a", "1.005")
        self.assertEqual(snap.settled, Decimal("1.01"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("98.99"))
        self.assertBalanced(ledger)

    def test_rounding_is_not_binary_float(self) -> None:
        # 0.1 + 0.2 is exactly 0.30 in Decimal, not 0.30000000000000004.
        ledger = self.ledger()
        ledger.reserve("a", "0.1")
        ledger.reserve("b", "0.2")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))

    def test_snapshot_text_is_stable_cents(self) -> None:
        ledger = self.ledger("5")
        ledger.reserve("a", "1")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "5.00", "reserved": "1.00", "settled": "0.00", "available": "4.00"},
        )


class TestNegativeAmounts(LedgerTestCase):
    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")

    def test_cap_of_minus_0004_is_rejected_before_rounding(self) -> None:
        # Rounded to cents this would be -0.00, which is not below zero.
        with self.assertRaises(LedgerError):
            CostLedger("-0.004")

    def test_hold_of_minus_0004_is_rejected_before_rounding(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))
        self.assertEqual(ledger.audit_log(), ())

    def test_charge_of_minus_0004_is_rejected_before_rounding(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertBalanced(ledger)

    def test_negative_hold_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger().reserve("a", "-1.00")

    def test_negative_charge_is_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")
        self.assertBalanced(ledger)


class TestOverBudgetRefusal(LedgerTestCase):
    def test_hold_above_cap_is_refused(self) -> None:
        ledger = self.ledger("10")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "10.01")
        self.assertEqual(ledger.audit_log(), ())
        self.assertBalanced(ledger)

    def test_holds_cannot_overcommit_cap(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("c", "0.01")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "6")  # available is now 0
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "4.01")
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertBalanced(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")  # available 3
        snap = ledger.settle("a", "6")  # excess 2 <= available 3
        self.assertEqual(snap.settled, Decimal("6.00"))
        self.assertEqual(snap.reserved, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_excess_is_recorded_in_audit_entry(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "5")
        settle = ledger.audit_log()[-1]
        self.assertEqual(settle.amount, Decimal("5.00"))
        self.assertEqual(settle.released, Decimal("0.00"))
        self.assertEqual(settle.excess, Decimal("1.00"))

    def test_cap_of_zero_refuses_any_hold(self) -> None:
        with self.assertRaises(BudgetExceededError):
            self.ledger("0").reserve("a", "0.01")


class TestReconciliationSteps(LedgerTestCase):
    """Reconcile after every kind of step."""

    def test_reconciles_through_mixed_steps(self) -> None:
        ledger = self.ledger("100")
        self.assertBalanced(ledger)

        ledger.reserve("below", "10.00")
        self.assertBalanced(ledger)  # still open
        ledger.reserve("exact", "20.00")
        self.assertBalanced(ledger)
        ledger.reserve("above", "15.00")
        self.assertBalanced(ledger)
        ledger.reserve("released", "5.00")
        self.assertBalanced(ledger)

        ledger.settle("below", "7.25")  # charged below hold
        self.assertBalanced(ledger)
        ledger.settle("exact", "20.00")  # charged exactly at hold
        self.assertBalanced(ledger)
        ledger.settle("above", "18.00")  # charged above hold, excess 3
        self.assertBalanced(ledger)
        ledger.release("released")  # released in full
        self.assertBalanced(ledger)

        self.assertEqual(ledger.snapshot().to_dict(), {
            "cap": "100.00",
            "reserved": "0.00",
            "settled": "45.25",
            "available": "54.75",
        })
        ledger.reserve("late", "0.01")  # still open after the others closed
        self.assertBalanced(ledger)

    def test_charged_below_hold_refund_reconciles(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "3.00")
        books = ledger.reconcile()
        self.assertEqual(books.holds, Decimal("5.00"))
        self.assertEqual(books.excess, Decimal("0.00"))
        self.assertEqual(books.settled, Decimal("3.00"))
        self.assertEqual(books.released, Decimal("2.00"))
        self.assertEqual(books.reserved, Decimal("0.00"))

    def test_charged_exactly_at_hold_reconciles(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        books = ledger.reconcile()
        self.assertEqual(books.released, Decimal("0.00"))
        self.assertEqual(books.excess, Decimal("0.00"))
        self.assertEqual(books.settled, Decimal("5.00"))

    def test_charged_above_hold_reconciles_with_excess(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "6.00")
        books = ledger.reconcile()
        self.assertEqual(books.excess, Decimal("1.00"))
        self.assertEqual(books.released, Decimal("0.00"))
        self.assertEqual(books.settled, Decimal("6.00"))
        self.assertTrue(books.balanced)

    def test_released_hold_reconciles(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        ledger.release("a")
        books = ledger.reconcile()
        self.assertEqual(books.released, Decimal("5.00"))
        self.assertEqual(books.reserved, Decimal("0.00"))

    def test_still_open_hold_reconciles(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        books = ledger.reconcile()
        self.assertEqual(books.reserved, Decimal("5.00"))
        self.assertEqual(books.settled, Decimal("0.00"))

    def test_reconcile_detects_corrupted_books(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        ledger._holds = Decimal("4.00")  # simulate a bookkeeping fault
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()

    def test_reconcile_detects_cap_overrun(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        ledger._reserved = Decimal("11.00")
        ledger._holds = Decimal("11.00")
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


class TestPartialRefundOnSettlement(LedgerTestCase):
    def test_partial_charge_releases_remainder(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "3.10")
        self.assertEqual(snap.settled, Decimal("3.10"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("6.90"))
        entry = ledger.audit_log()[-1]
        self.assertEqual(entry.released, Decimal("1.90"))
        self.assertEqual(entry.excess, Decimal("0.00"))

    def test_refund_frees_budget_for_later_steps(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "9.00")
        ledger.settle("a", "2.00")
        ledger.reserve("b", "8.00")  # possible only because 7.00 was refunded
        self.assertBalanced(ledger)

    def test_full_refund_when_charge_is_zero(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.audit_log()[-1].released, Decimal("4.00"))
        self.assertBalanced(ledger)

    def test_rounded_charge_is_used_for_refund(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.004")  # rounds to 1.00, refund 1.00
        self.assertEqual(ledger.audit_log()[-1].released, Decimal("1.00"))
        self.assertBalanced(ledger)


class TestInvalidTransitions(LedgerTestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(UnreservedStepError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_duplicate_reservation_refused_after_settlement(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(UnreservedStepError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_duplicate_reservation_refused_after_release(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = self.ledger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log(), ())

    def test_settling_twice_refused(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1.00")
        self.assertBalanced(ledger)

    def test_settling_released_step_refused(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1.00")
        self.assertBalanced(ledger)

    def test_releasing_unreserved_step_refused(self) -> None:
        with self.assertRaises(UnreservedStepError):
            self.ledger().release("ghost")

    def test_releasing_twice_refused(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_releasing_settled_step_refused(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_blank_step_id_refused(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger().reserve("  ", "1.00")

    def test_non_string_step_id_refused(self) -> None:
        with self.assertRaises(TypeError):
            self.ledger().reserve(7, "1.00")  # type: ignore[arg-type]


class TestSnapshotsAndAudit(LedgerTestCase):
    def test_snapshot_is_immutable_value(self) -> None:
        ledger = self.ledger("10")
        snap = ledger.reserve("a", "1.00")
        self.assertIsInstance(snap, BalanceSnapshot)
        ledger.reserve("b", "1.00")
        self.assertEqual(snap.reserved, Decimal("1.00"))

    def test_snapshot_fields_in_order(self) -> None:
        self.assertEqual(
            list(BalanceSnapshot.__dataclass_fields__),
            ["cap", "reserved", "settled", "available"],
        )

    def test_audit_entries_are_ordered_and_sequenced(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.00")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertTrue(all(isinstance(e, AuditEntry) for e in log))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = self.ledger("1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "-0.004")
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.ledger("10")
        ledger.reserve("a", "1.00")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_identical_sequences_give_identical_output(self) -> None:
        def run() -> tuple[dict[str, str], tuple[AuditEntry, ...]]:
            ledger = self.ledger("10")
            ledger.reserve("a", "3.333")
            ledger.settle("a", "2.5")
            return ledger.snapshot().to_dict(), ledger.audit_log()

        self.assertEqual(run(), run())

    def test_step_state_reports_lifecycle(self) -> None:
        ledger = self.ledger("10")
        self.assertIsNone(ledger.step_state("a"))
        ledger.reserve("a", "1.00")
        self.assertEqual(ledger.step_state("a"), "reserved")
        ledger.settle("a", "1.00")
        self.assertEqual(ledger.step_state("a"), "settled")


if __name__ == "__main__":
    unittest.main()
