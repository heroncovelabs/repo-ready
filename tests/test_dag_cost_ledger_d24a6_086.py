import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_086 import (
    AuditEntry,
    BalanceSnapshot,
    DagCostLedger,
    LedgerError,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)

    def test_rejects_invalid_and_non_finite(self) -> None:
        for value in ("abc", "NaN", "Infinity"):
            with self.subTest(value=value), self.assertRaises(LedgerError):
                to_cents("x", value)

    def test_repeated_thirds_stay_exact(self) -> None:
        ledger = DagCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "12.345")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("12.35"),
                released=Decimal("27.65"),
                available=Decimal("87.65"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10")
        snap = ledger.settle("a", "10")
        self.assertEqual(snap.settled, Decimal("10.00"))
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        snap = ledger.reserve("b", "7")
        self.assertEqual(snap.available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_allows_reservation_exactly_at_cap(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "30")
        self.assertEqual(ledger.reserve("b", "20").available, Decimal("0.00"))

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = DagCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger("-1")
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_rereserving_finished_step(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_rejects_double_settlement_and_release_after_settle(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_rejects_settle_after_release(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> DagCostLedger:
        ledger = DagCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "4.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "train", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("4.50")),
                (4, "release", "fetch", Decimal("0.50")),
                (5, "release", "train", Decimal("10.00")),
            ],
        )

    def test_entries_carry_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "4.50",
                "released": "10.50",
                "available": "15.50",
            },
        )

    def test_runs_are_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_audit_log_is_read_only(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
