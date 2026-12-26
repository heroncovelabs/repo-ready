import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_041 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        entry = ledger.reserve("a", "0.125")
        self.assertEqual(entry.amount, Decimal("0.13"))
        entry = ledger.settle("a", "0.114")
        self.assertEqual(entry.amount, Decimal("0.11"))
        self.assertEqual(entry.released, Decimal("0.02"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.11", "9.89"))

    def test_repeated_tenths_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.30", "0.00", "0.00"))

    def test_rejects_float_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "27.35")
        self.assertEqual(entry.amount, Decimal("27.35"))
        self.assertEqual(entry.released, Decimal("12.65"))
        self.assertEqual(ledger.released_total, Decimal("12.65"))
        self.assertEqual(ledger.charge_of("build"), Decimal("27.35"))
        self.assertEqual(ledger.state_of("build"), StepState.SETTLED)
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "27.35", "72.65"))

    def test_full_and_zero_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.settle("a", "4").released, Decimal("0.00"))
        self.assertEqual(ledger.settle("b", "0").released, Decimal("3.00"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "4.00", "6.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot(), snap("10.00", "4.00", "6.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        entry = ledger.release("a")
        self.assertEqual(entry.amount, Decimal("0.00"))
        self.assertEqual(entry.released, Decimal("7.50"))
        self.assertEqual(ledger.state_of("a"), StepState.RELEASED)
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.state_of("b"))
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.settle("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "21")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.state_of("a"), StepState.RESERVED)
        self.assertEqual(ledger.snapshot(), snap("50.00", "10.00", "0.00", "40.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_or_release_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_or_release_twice_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "12")
        ledger.settle("fetch", "3.40")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("12.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.40"), Decimal("1.60")),
                ("release", "train", Decimal("0.00"), Decimal("12.00")),
            ],
        )
        self.assertEqual(log[1].balance, snap("20.00", "17.00", "0.00", "3.00"))
        self.assertEqual(log[3].balance, snap("20.00", "0.00", "3.40", "16.60"))

    def test_runs_are_deterministic(self) -> None:
        first, second = self.run_workflow(), self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().to_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.40", "available": "16.60"},
        )


if __name__ == "__main__":
    unittest.main()
