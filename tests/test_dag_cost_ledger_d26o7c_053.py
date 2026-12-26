import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_053 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.1249"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.3333")
            ledger.settle(step, "0.3333")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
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
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "4.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_is_reusable(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7.50")
        ledger.reserve("b", "2.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")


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
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_settle_or_release_twice_rejected(self) -> None:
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
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("build", "20")
        ledger.settle("fetch", "8.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("10.00")),
                (2, "reserve", "build", Decimal("20.00")),
                (3, "settle", "fetch", Decimal("8.25")),
                (4, "release_remainder", "fetch", Decimal("1.75")),
                (5, "release", "build", Decimal("20.00")),
            ],
        )
        self.assertEqual(log[2].balance.reserved, Decimal("20.00"))
        self.assertEqual(log[2].balance.available, Decimal("21.75"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "50.00",
                "reserved": "0.00",
                "settled": "8.25",
                "released": "21.75",
                "available": "41.75",
            },
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
