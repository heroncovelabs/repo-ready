import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_129 import (
    AuditEntry,
    BalanceSnapshot,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("12.345"), Decimal("12.35"))
        self.assertEqual(to_cents("12.344"), Decimal("12.34"))
        self.assertEqual(to_cents(Decimal("0.005")), Decimal("0.01"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_rejects_float_bool_and_other_types(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)

    def test_rejects_malformed_and_non_finite(self) -> None:
        for bad in ("", "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestLedgerConstruction(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log(), [])

    def test_rejects_negative_or_malformed_cap(self) -> None:
        for bad in ("-1", -0.01, "x", 1.0):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                WorkflowCostLedger(bad)

    def test_snapshot_is_frozen(self) -> None:
        snap = WorkflowCostLedger(1).snapshot()
        with self.assertRaises(FrozenInstanceError):
            snap.cap = Decimal("2")  # type: ignore[misc]


class TestReserve(unittest.TestCase):
    def test_reserve_updates_balances_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        self.assertEqual(ledger.reserve("fetch", "0.10"), Decimal("0.10"))
        ledger.reserve("build", "0.20")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.70"))

    def test_reserve_rounds_to_cents(self) -> None:
        ledger = WorkflowCostLedger("1")
        self.assertEqual(ledger.reserve("a", "0.335"), Decimal("0.34"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.66"))

    def test_reserving_exact_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_refused_without_changes(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.90")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.11")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.90"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_rejects_negative_amount(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")

    def test_rejects_float_amount(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.5)

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "0.50")

    def test_empty_or_non_string_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")
        with self.assertRaises(TypeError):
            ledger.reserve(3, "1")  # type: ignore[arg-type]


class TestSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "2.00")
        released = ledger.settle("build", "1.25")
        self.assertEqual(released, Decimal("0.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.available, Decimal("8.75"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        self.assertEqual(ledger.settle("a", "1.00"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        self.assertEqual(ledger.settle("a", "0.994"), Decimal("0.01"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.99"))

    def test_actual_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "0.10")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.10")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.50"))

    def test_negative_actual_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.10")


class TestRelease(unittest.TestCase):
    def test_release_returns_hold_to_budget(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "2.00")
        self.assertEqual(ledger.release("a"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))

    def test_released_total_tracks_refunds_and_cancels(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.released_total, Decimal("0.00"))
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.25")
        self.assertEqual(ledger.released_total, Decimal("0.75"))
        ledger.reserve("b", "1.00")
        ledger.release("b")
        self.assertEqual(ledger.released_total, Decimal("1.75"))
        ledger.reserve("c", "0.50")
        ledger.settle("c", "0.50")
        self.assertEqual(ledger.released_total, Decimal("1.75"))

    def test_release_unknown_or_settled_refused(self) -> None:
        ledger = WorkflowCostLedger("3")
        with self.assertRaises(UnknownStepError):
            ledger.release("a")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "1.00")
        ledger.settle("a", "1.50")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log(),
            [
                AuditEntry(1, "reserve", "a", Decimal("2.00")),
                AuditEntry(2, "reserve", "b", Decimal("1.00")),
                AuditEntry(3, "settle", "a", Decimal("1.50")),
                AuditEntry(4, "release", "a", Decimal("0.50")),
                AuditEntry(5, "release", "b", Decimal("1.00")),
            ],
        )

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2")
        with self.assertRaises(UnknownStepError):
            ledger.settle("a", "0")
        self.assertEqual(ledger.audit_log(), [])

    def test_audit_log_is_a_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "0.10")
        ledger.audit_log().clear()
        self.assertEqual(len(ledger.audit_log()), 1)


class TestErrorHierarchy(unittest.TestCase):
    def test_all_refusals_are_ledger_errors(self) -> None:
        for cls in (
            OverBudgetError,
            DuplicateReservationError,
            UnknownStepError,
            InvalidTransitionError,
        ):
            with self.subTest(cls=cls):
                self.assertTrue(issubclass(cls, LedgerError))


if __name__ == "__main__":
    unittest.main()
