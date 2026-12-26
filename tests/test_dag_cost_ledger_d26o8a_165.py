import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_165 import (
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    LedgerError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("12.345"), Decimal("12.35"))
        self.assertEqual(to_cents("12.344"), Decimal("12.34"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.005")), Decimal("0.01"))

    def test_rejects_bad_values(self) -> None:
        for bad in (1.5, True, None, "abc", "NaN", "-0.01", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))


class TestCostLedgerBasics(unittest.TestCase):
    def test_initial_snapshot_and_open_entry(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual([e.action for e in ledger.audit_log], ["open"])
        self.assertEqual(ledger.audit_log[0].sequence, 1)

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "4.00"), Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))
        refund = ledger.settle("fetch", "2.50")
        self.assertEqual(refund, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("7.50"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3.00")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_exact_cent_rounding_on_reserve_and_settle(self) -> None:
        ledger = CostLedger("1.00")
        self.assertEqual(ledger.reserve("s", "0.345"), Decimal("0.35"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.65"))
        self.assertEqual(ledger.settle("s", "0.335"), Decimal("0.01"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.34"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.66"))

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = CostLedger("2.00")
        ledger.reserve("s", "2.00")
        self.assertEqual(ledger.settle("s", "0"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_exact_cap_is_allowed(self) -> None:
        ledger = CostLedger("3.00")
        ledger.reserve("a", "1.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_cap_accepts_zero(self) -> None:
        ledger = CostLedger("0")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "0.01")


class TestOverBudgetAndInvalidInput(unittest.TestCase):
    def test_over_budget_reservation_refused_and_not_recorded(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))
        self.assertEqual([e.step_id for e in ledger.audit_log], ["", "a"])

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_reservation_refused(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_negative_and_malformed_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1.00")
        ledger = CostLedger("5.00")
        for bad in ("-0.01", 1.25, "x", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_invalid_step_ids_rejected(self) -> None:
        ledger = CostLedger("5.00")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1.00")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_duplicate_even_after_settlement(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")

    def test_settling_twice_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_release_after_settle_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_release_unknown_or_twice_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.release("nope")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered_with_running_available(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "2.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("open", ""), ("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            [e.available for e in log],
            [Decimal("10.00"), Decimal("6.00"), Decimal("3.00"), Decimal("4.50"), Decimal("7.50")],
        )
        self.assertEqual(log[3].amount, Decimal("2.50"))

    def test_reconcile_clean_books(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "1.25")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.reconcile(), [])

    def test_snapshot_is_deterministic(self) -> None:
        first = CostLedger("7.10")
        second = CostLedger("7.10")
        for ledger in (first, second):
            ledger.reserve("x", "1.11")
            ledger.settle("x", "0.99")
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)


if __name__ == "__main__":
    unittest.main()
