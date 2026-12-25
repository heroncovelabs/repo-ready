import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_153 import (
    RELEASED,
    SETTLED,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_sums_have_no_binary_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.available, Decimal("0.00"))
        ledger.reserve("c", "0")

    def test_rejects_float_and_garbage(self) -> None:
        for bad in (0.1, True, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        snap = ledger.settle("fetch", "2.555")
        self.assertEqual(
            snap.as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.56",
                "released": "1.44",
                "available": "7.44",
            },
        )
        self.assertEqual(ledger.step_state("fetch"), SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("a"), RELEASED)

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_released_remainder_becomes_available_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserve_again_after_settle(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_twice_and_after_release(self) -> None:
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
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("build", "8")
        ledger.reserve("test", "5")
        ledger.settle("build", "6.499")
        ledger.release("test")
        return ledger

    def test_entries_are_ordered_with_balances(self) -> None:
        log = self._run().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, str(e.amount)) for e in log],
            [
                (1, "reserve", "build", "8.00"),
                (2, "reserve", "test", "5.00"),
                (3, "settle", "build", "6.50"),
                (4, "release_remainder", "build", "1.50"),
                (5, "release", "test", "5.00"),
            ],
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "6.50",
                "released": "6.50",
                "available": "13.50",
            },
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)

    def test_balance_invariant_holds_for_every_entry(self) -> None:
        for entry in self._run().audit_log:
            b = entry.balance
            self.assertEqual(b.available, b.cap - b.reserved - b.settled)


if __name__ == "__main__":
    unittest.main()
