import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_080 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.125"), Decimal("0.13"))
        self.assertEqual(to_cents("0.124"), Decimal("0.12"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))

    def test_repeated_small_amounts_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(0.1)
        with self.assertRaises(LedgerError):
            to_cents(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)

    def test_rejects_invalid_and_non_finite(self) -> None:
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                to_cents(bad)


class TestNegativeAmounts(unittest.TestCase):
    def test_rejects_negative_cap(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_rejects_negative_reservation_and_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(len(ledger.audit_log), 1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("extract", "40.00")
        entry = ledger.settle("extract", "27.345")
        self.assertEqual(entry.amount, Decimal("27.35"))
        self.assertEqual(entry.released, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        entry = ledger.settle("a", "5")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_zero_settlement_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        entry = ledger.settle("a", "0")
        self.assertEqual(entry.released, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("3.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_beyond_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_refuses_reservation_beyond_remaining_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "3")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "1.01")
        self.assertEqual(ledger.snapshot(), before)

    def test_refuses_settlement_beyond_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")

    def test_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def build(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "20")
        ledger.reserve("train", "25")
        ledger.settle("fetch", "12.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.build().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount, e.released) for e in log],
            [
                (1, "reserve", "fetch", Decimal("20.00"), Decimal("0.00")),
                (2, "reserve", "train", Decimal("25.00"), Decimal("0.00")),
                (3, "settle", "fetch", Decimal("12.50"), Decimal("7.50")),
                (4, "release", "train", Decimal("0.00"), Decimal("25.00")),
            ],
        )
        self.assertEqual(
            [e.snapshot.as_dict()["available"] for e in log],
            ["30.00", "5.00", "12.50", "37.50"],
        )

    def test_snapshots_are_deterministic(self) -> None:
        first = self.build()
        second = self.build()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {
                "cap": "50.00",
                "reserved": "0.00",
                "settled": "12.50",
                "released": "32.50",
                "available": "37.50",
            },
        )
        self.assertEqual(
            list(first.snapshot().as_dict()),
            ["cap", "reserved", "settled", "released", "available"],
        )

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = self.build()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
