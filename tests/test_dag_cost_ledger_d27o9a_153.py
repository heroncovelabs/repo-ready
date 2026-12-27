import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_153 import (
    BalanceSnapshot,
    InvalidTransitionError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "1.235"), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_rejects_floats_bools_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(ValueError):
            to_cents("x", "abc")
        with self.assertRaises(ValueError):
            to_cents("x", "NaN")

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            to_cents("x", "-0.01")


class TestReservations(unittest.TestCase):
    def test_reserve_rounds_and_reduces_available(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.reserve("build", "3.335")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("3.34"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("6.66"),
            ),
        )

    def test_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.99"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.01"))

    def test_reserving_exactly_the_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_reservation_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        with self.assertRaises(KeyError):
            ledger.step_state("b")

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_negative_amounts(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.50")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "2.755")
        self.assertEqual(snap.settled, Decimal("2.76"))
        self.assertEqual(snap.released, Decimal("1.24"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("7.24"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.24"))
        self.assertIs(ledger.step_state("a"), StepState.SETTLED)

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "4")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("4.00"))

    def test_settle_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "4.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.release("a")
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)


class TestInvalidTransitions(unittest.TestCase):
    def test_settle_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_settle_twice(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_settle_after_release(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_reserve_after_settle_is_duplicate(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")


class TestAuditAndSnapshots(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.5")
        ledger.release("train")
        return ledger

    def test_audit_log_is_ordered(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(log[2].amount, Decimal("3.50"))
        self.assertEqual(log[2].released, Decimal("1.50"))
        self.assertEqual(log[3].released, Decimal("10.00"))
        self.assertEqual(log[1].balance.available, Decimal("5.00"))

    def test_snapshots_are_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "16.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
