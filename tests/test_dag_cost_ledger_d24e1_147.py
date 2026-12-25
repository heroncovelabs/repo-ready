import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_147 import (
    BalanceSnapshot,
    InvalidTransitionError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(released), Decimal(available)
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "33.335"), Decimal("33.34"))
        self.assertEqual(to_cents("x", 7), Decimal("7.00"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(ValueError):
            to_cents("x", "abc")
        with self.assertRaises(ValueError):
            to_cents("x", "NaN")

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00", "0.00"))

    def test_reservation_amount_is_rounded(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.335")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.34"))
        self.assertEqual(ledger.snapshot().available, Decimal("6.66"))


class TestReservationsAndSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        ledger.reserve("test", "25.50")
        balance = ledger.settle("build", "31.27")
        self.assertEqual(balance, snap("100.00", "25.50", "31.27", "8.73", "43.23"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "10.00", "0.00", "0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("deploy", "20")
        balance = ledger.release("deploy")
        self.assertEqual(balance, snap("50.00", "0.00", "0.00", "20.00", "50.00"))
        self.assertEqual(ledger.step_state("deploy"), StepState.RELEASED)

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "0.00", "0.00", "4.00"))
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.01")

    def test_refuses_settlement_above_reservation(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)
        self.assertEqual(len(ledger.audit_log), 1)


class TestInvalidTransitions(unittest.TestCase):
    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_rejects_double_settle_and_settle_after_release(self) -> None:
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

    def test_failed_operations_leave_no_audit_entry(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "12.5")
        ledger.settle("fetch", "3.25")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "train", Decimal("12.50")),
                (3, "settle", "fetch", Decimal("3.25")),
                (4, "release", "fetch", Decimal("1.75")),
                (5, "release", "train", Decimal("12.50")),
            ],
        )
        self.assertEqual(log[2].balance, snap("20.00", "14.25", "3.25", "0.00", "2.50"))
        self.assertEqual(log[-1].balance, snap("20.00", "0.00", "3.25", "14.25", "16.75"))

    def test_output_is_deterministic(self) -> None:
        first = [e.to_dict() for e in self.run_workflow().audit_log]
        second = [e.to_dict() for e in self.run_workflow().audit_log]
        self.assertEqual(first, second)
        self.assertEqual(
            first[3],
            {
                "seq": 4,
                "action": "release",
                "step_id": "fetch",
                "amount": "1.75",
                "balance": {
                    "cap": "20.00",
                    "reserved": "12.50",
                    "settled": "3.25",
                    "released": "1.75",
                    "available": "4.25",
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
