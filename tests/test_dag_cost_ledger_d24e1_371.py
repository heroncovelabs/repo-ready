import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_371 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.1")
        ledger.reserve("b", "0.2")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_floats_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        balance = ledger.settle("build", "27.345")
        self.assertEqual(
            balance,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        balance = ledger.settle("a", "10")
        self.assertEqual(balance.settled, Decimal("10.00"))
        self.assertEqual(balance.released, Decimal("0.00"))
        self.assertEqual(balance.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        balance = ledger.release("a")
        self.assertEqual(balance.reserved, Decimal("0.00"))
        self.assertEqual(balance.released, Decimal("6.00"))
        self.assertEqual(balance.available, Decimal("10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        before = ledger.snapshot()
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "5.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "negative"):
            WorkflowCostLedger("-1")
        with self.assertRaisesRegex(LedgerError, "negative"):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("b", "5")
        with self.assertRaisesRegex(LedgerError, "negative"):
            self.ledger.settle("b", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "has no reservation"):
            self.ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "has no reservation"):
            self.ledger.release("ghost")

    def test_closed_steps_cannot_transition(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaisesRegex(LedgerError, "cannot settle step 'a' in state settled"):
            self.ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "cannot release step 'a' in state settled"):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "cannot settle step 'b' in state released"):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "build", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.50")),
                (4, "release", "fetch", Decimal("1.50")),
                (5, "release", "build", Decimal("10.00")),
            ],
        )
        self.assertEqual(log[2].balance.reserved, Decimal("11.50"))
        self.assertEqual(log[3].balance.reserved, Decimal("10.00"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "16.50",
            },
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)


if __name__ == "__main__":
    unittest.main()
