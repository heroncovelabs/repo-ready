import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_092 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepRecord,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(released), Decimal(available)
    )


class TestAmounts(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.124"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "0.00", "9.76"))
        self.assertEqual(ledger.step("a").reserved, Decimal("0.13"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.step("a").state, "reserved")


class TestLifecycle(unittest.TestCase):
    def test_settlement_releases_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        result = ledger.settle("build", "33.335")
        self.assertEqual(result, snap("100.00", "0.00", "33.34", "6.66", "66.66"))
        self.assertEqual(
            ledger.step("build"),
            StepRecord("build", "settled", Decimal("40.00"), Decimal("33.34"), Decimal("6.66")),
        )

    def test_settlement_of_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.settle("a", "10"), snap("10.00", "0.00", "10.00", "0.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), snap("10.00", "0.00", "0.00", "4.00", "10.00"))
        self.assertEqual(ledger.step("a").state, "released")

    def test_refund_makes_budget_available_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot(), snap("10.00", "3.00", "7.00", "3.00", "0.00"))


class TestRefusals(unittest.TestCase):
    def test_refuses_reservation_over_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget 4.00"):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "0.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_refuses_settlement_above_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step("a").state, "reserved")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already reserved"):
            ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_settling_or_releasing_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.release("ghost")
        with self.assertRaises(LedgerError):
            ledger.step("ghost")

    def test_rejects_transitions_from_closed_steps(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already released"):
            ledger.settle("b", "1")


class TestAudit(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("train", "30")
        ledger.settle("fetch", "8.5")
        ledger.release("train")
        return ledger

    def test_audit_log_is_ordered_with_snapshots(self) -> None:
        self.assertEqual(
            self.run_workflow().audit_log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("10.00"),
                           snap("50.00", "10.00", "0.00", "0.00", "40.00")),
                AuditEntry(2, "reserve", "train", Decimal("30.00"),
                           snap("50.00", "40.00", "0.00", "0.00", "10.00")),
                AuditEntry(3, "settle", "fetch", Decimal("8.50"),
                           snap("50.00", "30.00", "8.50", "1.50", "11.50")),
                AuditEntry(4, "release", "train", Decimal("30.00"),
                           snap("50.00", "0.00", "8.50", "31.50", "41.50")),
            ),
        )

    def test_snapshots_are_deterministic(self) -> None:
        first, second = self.run_workflow(), self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {"cap": "50.00", "reserved": "0.00", "settled": "8.50",
             "released": "31.50", "available": "41.50"},
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 4)


if __name__ == "__main__":
    unittest.main()
