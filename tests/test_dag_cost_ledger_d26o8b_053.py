import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_053 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def balance(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "10.125"), Decimal("10.13"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.available, Decimal("0.00"))
        ledger.settle("a", "0.1")
        ledger.settle("b", "0.2")
        self.assertEqual(ledger.snapshot(), balance("0.30", "0.00", "0.30", "0.00", "0.00"))

    def test_amounts_are_rounded_before_cap_check(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.004")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("1.00").reserve("a", "1.005")

    def test_rejects_floats_and_non_numbers(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("ten")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(snap, balance("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))

    def test_overrun_within_available_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "7.50")
        self.assertEqual(snap, balance("10.00", "0.00", "7.50", "0.00", "2.50"))

    def test_overrun_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.reserve("b", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "6.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)
        self.assertEqual(ledger.snapshot(), balance("10.00", "9.00", "0.00", "0.00", "1.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.33")
        snap = ledger.release("a")
        self.assertEqual(snap, balance("10.00", "0.00", "0.00", "3.33", "10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "20.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.available, Decimal("0.00"))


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

    def test_settled_or_released_steps_are_final(self) -> None:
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

    def test_failed_operations_leave_no_trace(self) -> None:
        ledger = WorkflowCostLedger("10")
        before = ledger.snapshot()
        for op in (lambda: ledger.reserve("a", "11"), lambda: ledger.settle("a", "1")):
            with self.assertRaises(LedgerError):
                op()
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.audit_log, ())


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("train")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("5.00"),
                           balance("20.00", "5.00", "0.00", "0.00", "15.00")),
                AuditEntry(2, "reserve", "train", Decimal("10.00"),
                           balance("20.00", "15.00", "0.00", "0.00", "5.00")),
                AuditEntry(3, "settle", "fetch", Decimal("3.50"),
                           balance("20.00", "10.00", "3.50", "1.50", "6.50")),
                AuditEntry(4, "release_remainder", "fetch", Decimal("1.50"),
                           balance("20.00", "10.00", "3.50", "1.50", "6.50")),
                AuditEntry(5, "release", "train", Decimal("10.00"),
                           balance("20.00", "0.00", "3.50", "11.50", "16.50")),
            ),
        )

    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("7.1")
        ledger.reserve("a", "2")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "7.10", "reserved": "2.00", "settled": "0.00", "released": "0.00", "available": "5.10"},
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        log = ledger.audit_log
        ledger.reserve("b", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log), 2)


if __name__ == "__main__":
    unittest.main()
