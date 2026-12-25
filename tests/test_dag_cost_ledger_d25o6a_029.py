import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_029 import (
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
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.1249"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "9.76"))

    def test_sum_of_thirds_is_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.33")
        self.assertEqual(ledger.snapshot().available, Decimal("0.01"))

    def test_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        released = ledger.settle("build", "27.35")
        self.assertEqual(released, Decimal("12.65"))
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "27.35", "72.65"))

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        self.assertEqual(ledger.release("a"), Decimal("4.50"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))

    def test_settling_above_hold_is_refused_and_hold_kept(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "3.00", "0.00", "7.00"))
        self.assertEqual(ledger.settle("a", "3"), Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_cannot_reserve_closed_step_again(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        self.ledger.reserve("b", "2")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")
        self.assertEqual(self.ledger.snapshot(), snap("10.00", "0.00", "1.00", "9.00"))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("train", "30")
        ledger.settle("fetch", "8.40")
        ledger.release("train")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("10.00"), snap("50.00", "10.00", "0.00", "40.00")),
                AuditEntry(2, "reserve", "train", Decimal("30.00"), snap("50.00", "40.00", "0.00", "10.00")),
                AuditEntry(3, "settle", "fetch", Decimal("8.40"), snap("50.00", "30.00", "8.40", "11.60")),
                AuditEntry(4, "release", "fetch", Decimal("1.60"), snap("50.00", "30.00", "8.40", "11.60")),
                AuditEntry(5, "release", "train", Decimal("30.00"), snap("50.00", "0.00", "8.40", "41.60")),
            ),
        )

    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "5.00", "reserved": "1.50", "settled": "0.00", "available": "3.50"},
        )

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
