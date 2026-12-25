import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_398 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def balance(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(released), Decimal(available)
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.334"))
        self.assertEqual(ledger.snapshot(), balance("10.01", "0.46", "0", "0", "9.55"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("abc")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(snap, balance("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        snap = ledger.settle("a", "10")
        self.assertEqual(snap, balance("10.00", "0.00", "10.00", "0.00", "0.00"))

    def test_cancel_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        snap = ledger.cancel("a")
        self.assertEqual(snap, balance("10.00", "0.00", "0.00", "4.50", "10.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        snap = ledger.reserve("b", "4")
        self.assertEqual(snap.available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), balance("50.00", "30.00", "0", "0", "20.00"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.cancel("ghost")

    def test_rejects_settling_twice_or_after_cancel(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.cancel("a")
        self.ledger.reserve("b", "1")
        self.ledger.cancel("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_running_balances(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "5")
        ledger.settle("a", "7.25")
        ledger.cancel("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", Decimal("10.00"), balance("20", "10", "0", "0", "10")),
                AuditEntry(2, "reserve", "b", Decimal("5.00"), balance("20", "15", "0", "0", "5")),
                AuditEntry(
                    3, "settle", "a", Decimal("7.25"), balance("20", "7.75", "7.25", "0", "5")
                ),
                AuditEntry(
                    4, "release", "a", Decimal("2.75"), balance("20", "5", "7.25", "2.75", "7.75")
                ),
                AuditEntry(
                    5, "release", "b", Decimal("5.00"), balance("20", "0", "7.25", "7.75", "12.75")
                ),
            ),
        )

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = WorkflowCostLedger("12.5")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.111")
            return [entry.balance.to_dict() for entry in ledger.audit_log]

        self.assertEqual(run(), run())
        self.assertEqual(
            run()[-1],
            {
                "cap": "12.50",
                "reserved": "0.00",
                "settled": "1.11",
                "released": "2.22",
                "available": "11.39",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
