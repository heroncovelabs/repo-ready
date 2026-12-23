import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_a11 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(str(to_cents("2")), "2.00")

    def test_rejects_negative_non_numeric_and_float(self) -> None:
        for bad in ("-0.01", Decimal("-1"), -5, "abc", "NaN", "Infinity", 0.1, True, None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]

    def test_cent_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for index in range(3):
            ledger.reserve(f"s{index}", "0.10")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.30", "0.00", "0.00"))


class TestReserveAndSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        entry = ledger.settle("fetch", "2.755")
        self.assertEqual(entry.amount, Decimal("2.76"))
        self.assertEqual(entry.released, Decimal("1.24"))
        self.assertEqual(ledger.released_usd, Decimal("1.24"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "2.76", "7.24"))
        self.assertEqual(ledger.step_state("fetch"), "settled")

    def test_full_and_zero_settlement(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.settle("a", "2").released, Decimal("0.00"))
        self.assertEqual(ledger.settle("b", "0").released, Decimal("3.00"))
        self.assertEqual(ledger.snapshot(), snap("5.00", "0.00", "2.00", "3.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1.50")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("1.50"))
        self.assertEqual(ledger.snapshot(), snap("5.00", "0.00", "0.00", "5.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.40")
        ledger.reserve("b", "0.60")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestRefusals(unittest.TestCase):
    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.41")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.60", "0.00", "0.40"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_rounding_applies_before_budget_check(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")
        ledger.reserve("a", "1.004")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.step_state("a"), "reserved")

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        for action in (
            lambda: ledger.settle("a", "0.10"),
            lambda: ledger.release("a"),
            lambda: ledger.reserve("a", "0.10"),
        ):
            with self.assertRaises(LedgerError):
                action()
        ledger.reserve("b", "1.00")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "0.10")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.50", "9.50"))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "2.50")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserved", "a", Decimal("3.00"), Decimal("0.00"),
                           snap("10.00", "3.00", "0.00", "7.00")),
                AuditEntry(2, "reserved", "b", Decimal("2.00"), Decimal("0.00"),
                           snap("10.00", "5.00", "0.00", "5.00")),
                AuditEntry(3, "settled", "a", Decimal("2.50"), Decimal("0.50"),
                           snap("10.00", "2.00", "2.50", "5.50")),
                AuditEntry(4, "released", "b", Decimal("0.00"), Decimal("2.00"),
                           snap("10.00", "0.00", "2.50", "7.50")),
            ),
        )

    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("7.5")
        ledger.reserve("a", "1.234")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "7.50", "reserved": "1.23", "settled": "0.00", "available": "6.27"},
        )


if __name__ == "__main__":
    unittest.main()
