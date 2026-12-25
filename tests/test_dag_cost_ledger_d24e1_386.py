import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_386 import (
    BalanceSnapshot,
    BudgetExceededError,
    InvalidTransitionError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.3349"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.46"))
        self.assertEqual(snap.available, Decimal("9.55"))

    def test_repeated_small_charges_are_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(5.0)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("build", "8.00")
        snap = ledger.settle("build", "5.25")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("20.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("5.25"),
                released=Decimal("2.75"),
                available=Decimal("14.75"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_records_no_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(snap.released, Decimal("6.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.50")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.51")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_is_reusable(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")

    def test_non_numeric_amount_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "ten")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "NaN")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[tuple[object, ...]]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "5")
            ledger.reserve("b", "3")
            ledger.settle("a", "4.40")
            ledger.release("b")
            return [
                (e.sequence, e.action, e.step_id, e.amount, e.balance.to_dict())
                for e in ledger.audit_log
            ]

        entries = run()
        self.assertEqual(entries, run())
        self.assertEqual(
            [(seq, action, step, amount) for seq, action, step, amount, _ in entries],
            [
                (1, "reserve", "a", Decimal("5.00")),
                (2, "reserve", "b", Decimal("3.00")),
                (3, "settle", "a", Decimal("4.40")),
                (4, "release_remainder", "a", Decimal("0.60")),
                (5, "release", "b", Decimal("3.00")),
            ],
        )
        self.assertEqual(
            entries[-1][4],
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "4.40",
                "released": "3.60",
                "available": "5.60",
            },
        )


if __name__ == "__main__":
    unittest.main()
