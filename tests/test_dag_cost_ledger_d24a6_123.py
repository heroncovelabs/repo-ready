import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_123 import (
    BalanceSnapshot,
    LedgerError,
    StepStatus,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", "0.124")
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "9.76"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.00", "0.30", "0.00"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_non_finite_and_malformed_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("NaN", "Infinity", "ten"):
            with self.assertRaises(ValueError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "40.00")
        record = ledger.settle("fetch", "27.33")
        self.assertEqual(record.status, StepStatus.SETTLED)
        self.assertEqual(record.settled, Decimal("27.33"))
        self.assertEqual(record.released, Decimal("12.67"))
        self.assertEqual(ledger.released_total, Decimal("12.67"))
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "27.33", "72.67"))

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot(), snap("50.00", "20.00", "30.00", "0.00"))

    def test_full_settlement_logs_no_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        record = ledger.release("a")
        self.assertEqual(record.status, StepStatus.RELEASED)
        self.assertEqual(record.settled, Decimal("0.00"))
        self.assertEqual(ledger.released_total, Decimal("4.00"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.00", "0.00", "3.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step("a").status, StepStatus.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settled_or_released_step_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        for step in ("a", "b"):
            with self.assertRaises(LedgerError):
                ledger.settle(step, "1")
            with self.assertRaises(LedgerError):
                ledger.release(step)


class TestSnapshotsAndAudit(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("plan", "5")
        ledger.reserve("build", "10")
        ledger.settle("plan", "4.50")
        ledger.release("build")
        return ledger

    def test_audit_log_is_ordered_with_post_operation_balances(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "plan", Decimal("5.00")),
                (2, "reserve", "build", Decimal("10.00")),
                (3, "settle", "plan", Decimal("4.50")),
                (4, "release", "plan", Decimal("0.50")),
                (5, "release", "build", Decimal("10.00")),
            ],
        )
        self.assertEqual(log[1].balance, snap("20.00", "15.00", "0.00", "5.00"))
        self.assertEqual(log[-1].balance, snap("20.00", "0.00", "4.50", "15.50"))

    def test_snapshots_are_deterministic(self) -> None:
        first, second = self.run_workflow(), self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "4.50", "available": "15.50"},
        )


if __name__ == "__main__":
    unittest.main()
