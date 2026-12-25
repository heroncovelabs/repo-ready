import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_109 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_float_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        balance = ledger.settle("build", "2.555")
        self.assertEqual(
            balance,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                available=Decimal("7.44"),
            ),
        )
        self.assertEqual(ledger.released_total, Decimal("1.44"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.44"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "1.25")
        balance = ledger.release("lint")
        self.assertEqual(balance.available, Decimal("5.00"))
        self.assertEqual(ledger.released_total, Decimal("1.25"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "9.99")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.02")
        self.assertEqual(ledger.snapshot().reserved, Decimal("9.99"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_or_closed_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "7.50")
            ledger.settle("fetch", "4.20")
            ledger.release("build")
            return ledger

        ledger = run()
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserved", "fetch", Decimal("5.00")),
                ("reserved", "build", Decimal("7.50")),
                ("settled", "fetch", Decimal("4.20")),
                ("released", "build", Decimal("0.00")),
            ],
        )
        self.assertEqual(
            log[-1].balance.to_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "4.20", "available": "15.80"},
        )
        self.assertEqual(run().audit_log, log)


if __name__ == "__main__":
    unittest.main()
