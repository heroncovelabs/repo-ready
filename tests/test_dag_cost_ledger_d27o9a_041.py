import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_041 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("build", "0.125")
        snap = ledger.settle("build", "0.115")
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.settled, Decimal("0.12"))
        self.assertEqual(snap.released, Decimal("0.01"))
        self.assertEqual(snap.available, Decimal("9.89"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"step{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_floats_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "40.00")
        snap = ledger.settle("fetch", "27.35")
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

    def test_full_charge_emits_no_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.50")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.50"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_settle_above_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().available, Decimal("20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("b", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "-1")

    def test_invalid_and_non_finite_amounts_rejected(self) -> None:
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                self.ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settle_or_release_twice_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.25")
        ledger.release("b")
        return ledger

    def test_entries_are_ordered(self) -> None:
        log = self._run().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "a", Decimal("8.00")),
                (2, "reserve", "b", Decimal("5.00")),
                (3, "settle", "a", Decimal("6.25")),
                (4, "release", "a", Decimal("1.75")),
                (5, "release", "b", Decimal("5.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(
            log[-1].snapshot.to_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "6.25",
                "released": "6.75",
                "available": "13.75",
            },
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)

    def test_snapshot_keys_in_fixed_order(self) -> None:
        keys = list(self._run().snapshot().to_dict())
        self.assertEqual(keys, ["cap", "reserved", "settled", "released", "available"])


if __name__ == "__main__":
    unittest.main()
