import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_029 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", Decimal("1.235")), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.reserved, Decimal("0.30"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("abc")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snapshot = ledger.settle("build", "2.555")
        self.assertEqual(
            snapshot,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                released=Decimal("1.44"),
                available=Decimal("7.44"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.44"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("test", "5")
        snapshot = ledger.settle("test", "5")
        self.assertEqual(snapshot.released, Decimal("0.00"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        snapshot = ledger.reserve("b", "7")
        self.assertEqual(snapshot.available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().available, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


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
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")

    def test_rejects_double_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "8")
            ledger.settle("fetch", "4.50")
            ledger.settle("build", "8")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            [(e.sequence, e.action, e.step_id) for e in first.audit_log],
            [
                (1, "reserve", "fetch"),
                (2, "reserve", "build"),
                (3, "settle", "fetch"),
                (4, "settle", "build"),
            ],
        )
        self.assertEqual(
            first.snapshot().to_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "12.50",
                "released": "0.50",
                "available": "7.50",
            },
        )
        self.assertEqual(first.audit_log[1].snapshot.reserved, Decimal("13.00"))


if __name__ == "__main__":
    unittest.main()
