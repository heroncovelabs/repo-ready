import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_092 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.124"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "0.00", "9.76"))

    def test_sums_are_exact_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.35")
        self.assertEqual(balance, snap("100.00", "0.00", "27.35", "12.65", "72.65"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        self.assertEqual(ledger.settle("a", "20"), snap("50.00", "0.00", "20.00", "0.00", "30.00"))

    def test_zero_settlement_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        self.assertEqual(ledger.settle("a", "0"), snap("50.00", "0.00", "0.00", "20.00", "50.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.reserve("b", "5")
        self.assertEqual(ledger.release("a"), snap("50.00", "5.00", "0.00", "20.00", "45.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.00", "0.00", "0.00", "3.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2")

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot(), snap("100.00", "10.00", "0.00", "0.00", "90.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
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
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_rejects_double_settle_and_settle_after_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        for action in (lambda: ledger.settle("a", "1"), lambda: ledger.release("a")):
            with self.assertRaises(LedgerError):
                action()
        for action in (lambda: ledger.settle("b", "1"), lambda: ledger.release("b")):
            with self.assertRaises(LedgerError):
                action()


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("build")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("5.00"), snap("20.00", "5.00", "0.00", "0.00", "15.00")),
                AuditEntry(2, "reserve", "build", Decimal("10.00"), snap("20.00", "15.00", "0.00", "0.00", "5.00")),
                AuditEntry(3, "settle", "fetch", Decimal("3.50"), snap("20.00", "10.00", "3.50", "1.50", "6.50")),
                AuditEntry(4, "release", "build", Decimal("10.00"), snap("20.00", "0.00", "3.50", "11.50", "16.50")),
            ),
        )

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "6")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_identical_runs_are_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "4.445")
            ledger.settle("x", "1.005")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {"cap": "9.99", "reserved": "0.00", "settled": "1.01", "released": "3.44", "available": "8.98"},
        )


if __name__ == "__main__":
    unittest.main()
