import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_065 import (
    AuditEntry,
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    InvalidTransitionError,
    LedgerError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("25.005"), Decimal("25.01"))
        self.assertEqual(to_cents("0.994"), Decimal("0.99"))
        self.assertEqual(to_cents(" 3 "), Decimal("3.00"))
        self.assertEqual(to_cents(7), Decimal("7.00"))
        self.assertEqual(to_cents(Decimal("1.2")), Decimal("1.20"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("", "abc", "-0.01", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestCostLedgerBalances(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("100")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("100.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("100.00"),
            ),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("100")
        self.assertEqual(ledger.reserve("fetch", "40"), Decimal("40.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("60.00"))
        remainder = ledger.settle("fetch", "25.005")
        self.assertEqual(remainder, Decimal("14.99"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("25.01"))
        self.assertEqual(snap.available_usd, Decimal("74.99"))
        self.assertEqual(ledger.released_usd, Decimal("14.99"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.settle("a", "4"), Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_settle_zero_refunds_whole_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.settle("a", "0"), Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("10.00"))

    def test_release_returns_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.333")
        self.assertEqual(ledger.release("a"), Decimal("3.33"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("10.00"))
        self.assertEqual(ledger.released_usd, Decimal("3.33"))

    def test_multi_step_workflow(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("plan", "10")
        ledger.reserve("build", "30")
        ledger.settle("plan", "8.50")
        ledger.release("build")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("8.50"))
        self.assertEqual(snap.available_usd, Decimal("41.50"))
        self.assertEqual(ledger.released_usd, Decimal("31.50"))

    def test_reserve_exactly_available_is_allowed(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_over_cap_is_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("7.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_rounded_reservation_checked_after_rounding(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "9.994")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "0.016")
        ledger.reserve("c", "0.005")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertIn("a", [e.step_id for e in ledger.audit_log if e.action == "reserve"])
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))

    def test_budget_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_release_unreserved_or_settled_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_negative_and_malformed_amounts_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "x")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.0)
        with self.assertRaises(ValueError):
            CostLedger("-5")

    def test_empty_step_id_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")

    def test_refused_operations_leave_no_audit_entry(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        before = ledger.audit_log
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, before)


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "5")
        ledger.settle("a", "3")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", Decimal("5.00")),
                AuditEntry(2, "reserve", "b", Decimal("5.00")),
                AuditEntry(3, "settle", "a", Decimal("3.00")),
                AuditEntry(4, "release", "a", Decimal("2.00")),
                AuditEntry(5, "release", "b", Decimal("5.00")),
            ),
        )

    def test_audit_entries_are_frozen(self) -> None:
        entry = AuditEntry(1, "reserve", "a", Decimal("1.00"))
        with self.assertRaises(FrozenInstanceError):
            entry.action = "settle"  # type: ignore[misc]

    def test_reconcile_matches_current_state(self) -> None:
        ledger = CostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "6")
        ledger.settle("a", "4.10")
        report = ledger.reconcile()
        self.assertTrue(report.matches)
        self.assertEqual(report.current, ledger.snapshot())
        self.assertEqual(report.replayed, ledger.snapshot())
        self.assertEqual(report.released_usd, Decimal("0.90"))

    def test_reconcile_empty_ledger(self) -> None:
        report = CostLedger("3").reconcile()
        self.assertTrue(report.matches)
        self.assertEqual(report.released_usd, Decimal("0.00"))


if __name__ == "__main__":
    unittest.main()
