import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_171 import (
    RELEASED,
    RESERVED,
    SETTLED,
    BalanceSnapshot,
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


def balance(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(released), Decimal(available)
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_small_amounts_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            to_cents(True)  # type: ignore[arg-type]
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", Decimal("-0.50"))
        self.assertEqual(ledger.step_state("a"), RESERVED)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.755")
        self.assertEqual(snap, balance("10.00", "0.00", "2.76", "1.24", "7.24"))
        self.assertEqual(ledger.step_state("build"), SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap, balance("5.00", "0.00", "5.00", "0.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap, balance("5.00", "0.00", "0.00", "3.00", "5.00"))
        self.assertEqual(ledger.step_state("a"), RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot(), balance("10.00", "6.00", "0.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settle_or_release_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_closed_step_cannot_transition(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "0")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("10").reserve(" ", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "train", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.50")),
                (4, "release", "fetch", Decimal("1.50")),
                (5, "release", "train", Decimal("10.00")),
            ],
        )
        self.assertEqual(log[-1].balance, balance("20.00", "0.00", "3.50", "11.50", "16.50"))

    def test_snapshots_are_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().to_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "16.50",
            },
        )

    def test_invariant_holds_after_every_entry(self) -> None:
        for entry in self.run_workflow().audit_log:
            snap = entry.balance
            self.assertEqual(snap.reserved + snap.settled + snap.available, snap.cap)


if __name__ == "__main__":
    unittest.main()
