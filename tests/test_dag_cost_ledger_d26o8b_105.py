import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_105 import (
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


class TestRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_exact_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.334"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.46", "0", "0", "9.55"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
            ledger.settle(f"s{index}", "0.10")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0", "1.00", "0", "0.00"))

    def test_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_rejects_non_numeric_strings(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.35")
        self.assertEqual(balance, snap("100", "0", "27.35", "12.65", "72.65"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("test", "20")
        self.assertEqual(ledger.settle("test", "20"), snap("50", "0", "20", "0", "30"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("deploy", "15.50")
        self.assertEqual(ledger.release("deploy"), snap("50", "0", "0", "15.50", "50"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "10.01")
        self.assertEqual(ledger.snapshot(), snap("100", "10", "0", "0", "90"))


class TestBudget(unittest.TestCase):
    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("25.00")
        ledger.reserve("a", "20.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5.01")
        self.assertEqual(ledger.snapshot(), snap("25", "20", "0", "0", "5"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("25.00")
        ledger.reserve("a", "20.00")
        self.assertEqual(ledger.reserve("b", "5.00").available, Decimal("0"))

    def test_settled_refund_frees_budget_for_later_steps(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.reserve("b", "4").available, Decimal("0"))

    def test_negative_amounts_are_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")


class TestTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")
        self.ledger.reserve("a", "10")

    def test_duplicate_reservation_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_reservation_cannot_be_reused_after_settlement(self) -> None:
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("missing")

    def test_double_settlement_is_refused(self) -> None:
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "5")

    def test_settle_after_release_is_refused(self) -> None:
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "5")

    def test_release_after_settlement_is_refused(self) -> None:
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("30")
        ledger.reserve("a", "10")
        ledger.reserve("b", "5")
        ledger.settle("a", "7.50")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", Decimal("10"), snap("30", "10", "0", "0", "20")),
                AuditEntry(2, "reserve", "b", Decimal("5"), snap("30", "15", "0", "0", "15")),
                AuditEntry(3, "settle", "a", Decimal("7.50"), snap("30", "7.50", "7.50", "0", "15.00")),
                AuditEntry(4, "release", "a", Decimal("2.50"), snap("30", "5", "7.50", "2.50", "17.50")),
                AuditEntry(5, "release", "b", Decimal("5"), snap("30", "0", "7.50", "7.50", "22.50")),
            ),
        )

    def test_same_operations_produce_identical_logs(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("12.34")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.115")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
