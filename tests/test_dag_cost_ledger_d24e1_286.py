import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_286 import (
    CostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    NegativeAmountError,
    OverBudgetError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("2.345"), Decimal("2.35"))
        self.assertEqual(to_cents(Decimal("10")), Decimal("10.00"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_negative_zero_normalised(self) -> None:
        self.assertEqual(str(to_cents("0")), "0.00")

    def test_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(1.5)

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(True)

    def test_rejects_bad_string(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("abc")

    def test_rejects_non_finite(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("NaN")
        with self.assertRaises(LedgerError):
            to_cents("Infinity")

    def test_rejects_negative(self) -> None:
        with self.assertRaises(NegativeAmountError):
            to_cents("-0.01")
        with self.assertRaises(NegativeAmountError):
            to_cents("-0.001")

    def test_rejects_too_large(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("1e30")


class TestReserveAndCap(unittest.TestCase):
    def test_cap_accepts_str_int_decimal(self) -> None:
        self.assertEqual(CostLedger("10.00").snapshot()["cap"], "10.00")
        self.assertEqual(CostLedger(10).snapshot()["cap"], "10.00")
        self.assertEqual(CostLedger(Decimal("10.1")).snapshot()["cap"], "10.10")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(NegativeAmountError):
            CostLedger("-1")

    def test_reserve_updates_balances(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("a", "4.00"), Decimal("4.00"))
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "4.00", "settled": "0.00", "available": "6.00"},
        )

    def test_reserve_exact_cap_allowed(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_over_budget_refused(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        self.assertEqual(ledger.snapshot()["reserved"], "3.00")
        self.assertEqual(len(ledger.audit_log), 1)

    def test_over_budget_counts_settled_spend(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.01")

    def test_negative_reserve_rejected(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(NegativeAmountError):
            ledger.reserve("a", "-1.00")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")

    def test_reserve_after_release_is_duplicate(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")

    def test_empty_step_id_rejected(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")


class TestSettle(unittest.TestCase):
    def test_partial_refund_released_to_budget(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.settle("a", "2.50"), Decimal("2.50"))
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        actions = [(e.action, str(e.amount)) for e in ledger.audit_log]
        self.assertEqual(actions, [("reserve", "4.00"), ("settle", "2.50"), ("release", "1.50")])

    def test_settle_full_amount_no_release_entry(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_settle_zero_refunds_everything(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot()["available"], "10.00")

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        self.assertEqual(ledger.settle("a", "0.333"), Decimal("0.33"))
        self.assertEqual(ledger.snapshot()["available"], "9.67")

    def test_actual_above_hold_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot()["reserved"], "1.00")

    def test_negative_actual_rejected(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(NegativeAmountError):
            ledger.settle("a", "-0.10")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1.00")

    def test_double_settle_rejected(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.50")

    def test_settle_after_release_rejected(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.50")


class TestRelease(unittest.TestCase):
    def test_release_frees_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        self.assertEqual(ledger.snapshot()["available"], "10.00")
        self.assertEqual(ledger.audit_log[-1].action, "release")

    def test_release_unreserved_rejected(self) -> None:
        with self.assertRaises(UnreservedStepError):
            CostLedger("10.00").release("ghost")

    def test_release_twice_rejected(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")


class TestSnapshotAndAudit(unittest.TestCase):
    def test_snapshot_is_deterministic(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.10")
        self.assertEqual(ledger.snapshot(), ledger.snapshot())
        self.assertEqual(list(ledger.snapshot()), ["cap", "reserved", "settled", "available"])

    def test_audit_log_ordered_with_sequence(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "1.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "a"), ("release", "b")],
        )
        self.assertEqual(log[-1].available_after, Decimal("9.00"))

    def test_failed_operations_leave_no_trace(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "0.10")
        self.assertEqual(ledger.audit_log, ())

    def test_reconcile_matches_books(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "3.25")
        ledger.release("b")
        self.assertEqual(ledger.reconcile(), ledger.snapshot())
        self.assertEqual(ledger.reconcile()["available"], "6.75")


if __name__ == "__main__":
    unittest.main()
