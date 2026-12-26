import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_065 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("x", "1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sub_cent_amounts_accumulate_exactly(self) -> None:
        ledger = WorkflowCostLedger("wf", "1")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.1")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger("wf", 1.5)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(ValueError):
            to_cents("x", "abc")
        with self.assertRaises(ValueError):
            to_cents("x", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("wf", "100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "25.555")
        self.assertEqual(entry.amount, Decimal("25.56"))
        self.assertEqual(entry.released, Decimal("14.44"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.56"),
                released=Decimal("14.44"),
                available=Decimal("74.44"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("wf", "10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.settle("a", "10").released, Decimal("0.00"))
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("wf", "10")
        ledger.reserve("a", "4")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("4.00"))
        self.assertEqual(ledger.available, Decimal("10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)


class TestBudgetRefusal(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("wf", "50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.available, Decimal("20.00"))
        ledger.reserve("b", "20")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_released_budget_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("wf", "50")
        ledger.reserve("a", "50")
        ledger.settle("a", "20")
        ledger.reserve("b", "30")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_settlement_cannot_exceed_hold(self) -> None:
        ledger = WorkflowCostLedger("wf", "50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("wf", "100")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("wf", "-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_rejects_closing_a_step_twice(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")

    def test_failed_operations_leave_no_audit_trace(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        self.assertEqual(self.ledger.audit_log, ())


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("wf", "20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "12.5")
        ledger.settle("fetch", "3.333")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            [e.balance.as_dict() for e in log],
            [
                {"cap": "20.00", "reserved": "5.00", "settled": "0.00", "released": "0.00", "available": "15.00"},
                {"cap": "20.00", "reserved": "17.50", "settled": "0.00", "released": "0.00", "available": "2.50"},
                {"cap": "20.00", "reserved": "12.50", "settled": "3.33", "released": "1.67", "available": "4.17"},
                {"cap": "20.00", "reserved": "0.00", "settled": "3.33", "released": "14.17", "available": "16.67"},
            ],
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)


if __name__ == "__main__":
    unittest.main()
