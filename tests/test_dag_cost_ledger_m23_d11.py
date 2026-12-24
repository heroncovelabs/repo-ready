import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_d11 import (
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)

    def test_rejects_negative_and_non_finite(self) -> None:
        for bad in ("-0.01", "NaN", "Infinity", "abc"):
            with self.subTest(value=bad), self.assertRaises(LedgerError):
                to_cents("x", bad)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_reserve_rounds_to_cents_and_holds_budget(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.333")
        ledger.reserve("b", "0.335")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.67"))
        self.assertEqual(snap.available, Decimal("0.33"))

    def test_settle_with_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("plan", "2.00")
        entry = ledger.settle("plan", "1.255")
        self.assertEqual(entry.amount, Decimal("1.26"))
        self.assertEqual(entry.released, Decimal("0.74"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "5.00",
                "reserved": "0.00",
                "settled": "1.26",
                "released": "0.74",
                "available": "3.74",
            },
        )
        self.assertIs(ledger.step_state("plan"), StepState.SETTLED)

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        entry = ledger.settle("a", "1.00")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "2.50")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("2.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.40")
        ledger.reserve("b", "0.60")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_reservation_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.41")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_rounding_up_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "1.005")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "1.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)

    def test_rejects_negative_amounts(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "0.50")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "4")
            ledger.settle("fetch", "2.10")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(log[2].released, Decimal("0.90"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.10",
                "released": "4.90",
                "available": "7.90",
            },
        )
        for entry in log:
            snap = entry.balance
            self.assertEqual(snap.reserved + snap.settled + snap.available, snap.cap)


if __name__ == "__main__":
    unittest.main()
