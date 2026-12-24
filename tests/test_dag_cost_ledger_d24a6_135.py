import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_135 import (
    AuditEntry,
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        ledger.reserve("a", "0.125")
        ledger.reserve("b", "0.124")
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "9.76"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        self.assertEqual(ledger.snapshot(), snap("100.00", "40.00", "0.00", "60.00"))
        balance = ledger.settle("build", "27.33")
        self.assertEqual(balance, snap("100.00", "0.00", "27.33", "72.67"))
        self.assertEqual(ledger.released_total, Decimal("12.67"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.67"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("skip", "20")
        balance = ledger.release("skip")
        self.assertEqual(balance, snap("50.00", "0.00", "0.00", "50.00"))
        self.assertEqual(ledger.released_total, Decimal("20.00"))
        self.assertEqual(ledger.step_state("skip"), "released")

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestBudget(unittest.TestCase):
    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot(), snap("10.00", "10.00", "0.00", "0.00"))

    def test_released_remainder_is_reusable(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.01")
        ledger.settle("a", "7.50")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.audit_log[-1].action, "reserve")


class TestTransitions(unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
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
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "3.25")
            ledger.release("train")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.25"), Decimal("1.75")),
                ("release", "train", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(
            log[2].balance.to_dict(),
            {"cap": "20.00", "reserved": "10.00", "settled": "3.25", "available": "6.75"},
        )
        self.assertEqual(log[3].balance, snap("20.00", "0.00", "3.25", "16.75"))

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
