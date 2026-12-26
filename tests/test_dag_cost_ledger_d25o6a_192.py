import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_192 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "1.235"), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_avoids_binary_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(LedgerError):
            to_cents("x", "ten")
        with self.assertRaises(LedgerError):
            to_cents("x", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.555")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                released=Decimal("1.44"),
                available=Decimal("7.44"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.44"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "1")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaisesRegex(LedgerError, "negative"):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "negative"):
            ledger.reserve("a", "-0.01")
        ledger.reserve("b", "1")
        with self.assertRaisesRegex(LedgerError, "negative"):
            ledger.settle("b", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "unreserved"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "unreserved"):
            ledger.release("ghost")

    def test_rejects_transitions_from_terminal_states(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "state 'settled'"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "state 'settled'"):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "state 'released'"):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "3.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[2].to_dict(),
            {
                "sequence": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "3.25",
                "released": "1.75",
                "snapshot": {
                    "cap": "20.00",
                    "reserved": "10.00",
                    "settled": "3.25",
                    "released": "1.75",
                    "available": "6.75",
                },
            },
        )

    def test_replay_is_deterministic(self) -> None:
        first = [e.to_dict() for e in self.run_workflow().audit_log]
        second = [e.to_dict() for e in self.run_workflow().audit_log]
        self.assertEqual(first, second)

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
