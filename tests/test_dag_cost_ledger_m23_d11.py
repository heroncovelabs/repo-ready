import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_d11 import (
    BalanceSnapshot,
    CostLedgerError,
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
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.35")
        self.assertEqual(balance, snap("100.00", "0.00", "27.35", "72.65"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.amount, Decimal("27.35"))
        self.assertEqual(entry.released, Decimal("12.65"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "10.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        balance = ledger.release("a")
        self.assertEqual(balance, snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("4.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.00", "3.00", "0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "20.01")
        ledger.reserve("b", "20.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "10.01")

    def test_refusal_leaves_state_and_log_untouched(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        before = (ledger.snapshot(), ledger.audit_log)
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "3")
        self.assertEqual((ledger.snapshot(), ledger.audit_log), before)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-1")

    def test_non_numeric_amount_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1e40")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(CostLedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("ghost")

    def test_settling_twice_or_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(CostLedgerError):
            ledger.settle("b", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("b")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "10")
            ledger.settle("fetch", "4.50")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            [e.balance.as_dict() for e in log],
            [
                {"cap": "20.00", "reserved": "5.00", "settled": "0.00", "available": "15.00"},
                {"cap": "20.00", "reserved": "15.00", "settled": "0.00", "available": "5.00"},
                {"cap": "20.00", "reserved": "10.00", "settled": "4.50", "available": "5.50"},
                {"cap": "20.00", "reserved": "0.00", "settled": "4.50", "available": "15.50"},
            ],
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
