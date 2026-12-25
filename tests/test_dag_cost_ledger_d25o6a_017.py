import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_017 import (
    AuditEntry,
    BalanceSnapshot,
    BudgetExceededError,
    LedgerError,
    WorkflowCostLedger,
)


class TestReservations(unittest.TestCase):
    def test_reserve_and_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("fetch", "3.333"), Decimal("3.33"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("3.33"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("6.67"),
            ),
        )

    def test_exact_cent_rounding_half_up(self) -> None:
        ledger = WorkflowCostLedger(Decimal("1.00"))
        self.assertEqual(ledger.reserve("a", Decimal("0.005")), Decimal("0.01"))
        self.assertEqual(ledger.reserve("b", "0.004"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("0.01"))

    def test_decimal_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger(1)
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("0.30"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.70"))

    def test_reserve_up_to_cap_exactly(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_zero_amount_and_zero_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger(0)
        self.assertEqual(ledger.reserve("free", 0), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_over_budget_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "9.99")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "0.02")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("9.99"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_over_budget_counts_settled_spend(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")
        self.assertEqual(ledger.reserve("b", "2"), Decimal("2.00"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.33")
        ledger.reserve("b", "6.67")
        self.assertEqual(ledger.settle("a", "2.5"), Decimal("0.83"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("6.67"),
                settled_usd=Decimal("2.50"),
                available_usd=Decimal("0.83"),
            ),
        )

    def test_settle_full_hold_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("2.00"))

    def test_settle_zero_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", 0), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("5.00"))

    def test_settle_over_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")

    def test_settle_twice_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")


class TestRelease(unittest.TestCase):
    def test_release_returns_hold(self) -> None:
        ledger = WorkflowCostLedger("4")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("4.00"))

    def test_release_unreserved_refused(self) -> None:
        ledger = WorkflowCostLedger("4")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_release_then_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("4")
        ledger.reserve("a", "3")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")


class TestInvalidInputs(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_negative_amounts_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", -1)

    def test_floats_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)

    def test_non_finite_and_malformed_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("NaN", "Infinity", "abc", "", None, True):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_blank_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")

    def test_step_id_is_stripped(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve(" a ", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_with_refund(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.33")
        ledger.reserve("b", "1")
        ledger.settle("a", "2.5")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log(),
            (
                AuditEntry(1, "reserve", "a", Decimal("3.33")),
                AuditEntry(2, "reserve", "b", Decimal("1.00")),
                AuditEntry(3, "settle", "a", Decimal("2.50")),
                AuditEntry(4, "refund", "a", Decimal("0.83")),
                AuditEntry(5, "release", "b", Decimal("1.00")),
            ),
        )

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_a_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(log), 1)


if __name__ == "__main__":
    unittest.main()
