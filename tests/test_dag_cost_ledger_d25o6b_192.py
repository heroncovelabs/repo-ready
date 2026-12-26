import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_192 import (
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
        ledger.reserve("b", "0.124")
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "0.00", "9.76"))

    def test_sums_are_exact_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        ledger.settle("a", "0.1")
        ledger.settle("b", "0.2")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.00", "0.30", "0.00", "0.00"))

    def test_accepts_int_and_decimal(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", Decimal("1.5"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.50"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(ValueError):
            ledger.reserve("a", "abc")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.35")
        self.assertEqual(balance, snap("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.settle("a", "10"), snap("10.00", "0.00", "10.00", "0.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), snap("10.00", "0.00", "0.00", "4.00", "10.00"))

    def test_settle_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "3.00", "0.00", "0.00", "7.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "0.00", "20.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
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

    def test_closed_holds_cannot_be_reused(self) -> None:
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
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "4.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("5.00"), Decimal("0.00"),
                           snap("20.00", "5.00", "0.00", "0.00", "15.00")),
                AuditEntry(2, "reserve", "train", Decimal("10.00"), Decimal("0.00"),
                           snap("20.00", "15.00", "0.00", "0.00", "5.00")),
                AuditEntry(3, "settle", "fetch", Decimal("4.50"), Decimal("0.50"),
                           snap("20.00", "10.00", "4.50", "0.50", "5.50")),
                AuditEntry(4, "release", "train", Decimal("0.00"), Decimal("10.00"),
                           snap("20.00", "0.00", "4.50", "10.50", "15.50")),
            ),
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_snapshot_as_dict(self) -> None:
        self.assertEqual(
            self.run_workflow().snapshot().as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "4.50",
                "released": "10.50",
                "available": "15.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
