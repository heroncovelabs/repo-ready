import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_180 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("build", "0.125")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.13"))
        self.assertEqual(snap.available, Decimal("9.88"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("build", 0.1)

    def test_non_finite_and_garbage_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("train", "40.00")
        snap = ledger.settle("train", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_full_release_without_charge(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("skip-me", "3.00")
        snap = ledger.release("skip-me")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_settle_exactly_reserved_releases_zero(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "2.50")
        snap = ledger.settle("a", "2.50")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")

    def test_settle_above_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10.00")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.001")
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-0.50")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")
        self.ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "1.00")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1.00")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("fetch", "5.00")
        ledger.reserve("build", "10.00")
        ledger.settle("fetch", "3.25")
        ledger.release("build")
        log = ledger.audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "build", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.25")),
                (4, "release", "fetch", Decimal("1.75")),
                (5, "release", "build", Decimal("10.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[1].balance.available, Decimal("5.00"))
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {
                "cap": "3.00",
                "reserved": "1.50",
                "settled": "0.00",
                "released": "0.00",
                "available": "1.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
