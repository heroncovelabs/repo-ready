import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_192 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.124"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "9.76"))

    def test_repeated_small_charges_are_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00"))

    def test_rejects_floats_and_non_finite(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("abc")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        result = ledger.settle("build", "27.35")
        self.assertEqual(result, snap("100.00", "0.00", "27.35", "72.65"))
        self.assertEqual(ledger.released, Decimal("12.65"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("x", "20")
        ledger.settle("x", "20")
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("x", "20")
        self.assertEqual(ledger.settle("x", "0"), snap("50.00", "0.00", "0.00", "50.00"))
        self.assertEqual(ledger.released, Decimal("20.00"))

    def test_release_cancels_reservation(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("x", "20")
        self.assertEqual(ledger.release("x"), snap("50.00", "0.00", "0.00", "50.00"))
        self.assertEqual(ledger.step_state("x"), "released")

    def test_settled_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot(), snap("10.00", "4.00", "6.00", "0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.51")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.50", "0.00", "2.50"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_allows_reservation_up_to_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settlement_cannot_exceed_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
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


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "5")
        ledger.settle("a", "8")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", Decimal("10.00"), snap("20.00", "10.00", "0.00", "10.00")),
                AuditEntry(2, "reserve", "b", Decimal("5.00"), snap("20.00", "15.00", "0.00", "5.00")),
                AuditEntry(3, "settle", "a", Decimal("8.00"), snap("20.00", "7.00", "8.00", "5.00")),
                AuditEntry(4, "release", "a", Decimal("2.00"), snap("20.00", "5.00", "8.00", "7.00")),
                AuditEntry(5, "release", "b", Decimal("5.00"), snap("20.00", "0.00", "8.00", "12.00")),
            ),
        )

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = WorkflowCostLedger("3.33")
            ledger.reserve("a", "1.111")
            ledger.settle("a", "0.555")
            return [entry.balance.as_dict() for entry in ledger.audit_log]

        self.assertEqual(run(), run())
        self.assertEqual(
            run()[-1],
            {"cap": "3.33", "reserved": "0.00", "settled": "0.56", "available": "2.77"},
        )


if __name__ == "__main__":
    unittest.main()
