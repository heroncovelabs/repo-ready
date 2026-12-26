import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_092 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.004")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.00"))
        self.assertEqual(ledger.reserve("a", "0.005"), Decimal("0.01"))
        self.assertEqual(ledger.reserve("b", Decimal("1.234")), Decimal("1.23"))

    def test_repeated_dimes_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        self.assertEqual(ledger.settle("build", "27.35"), Decimal("12.65"))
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

    def test_zero_charge_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2.50")
        self.assertEqual(ledger.settle("lint", 0), Decimal("2.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2.50")
        self.assertEqual(ledger.release("lint"), Decimal("2.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.reserve("b", "20.00"), Decimal("20.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_refused_reservation_leaves_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))
        self.assertEqual(ledger.audit_log, ())
        ledger.reserve("a", "1")

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        self.assertEqual(ledger.reserve("b", "6"), Decimal("6.00"))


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

    def test_settle_or_release_after_close_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "8")
        ledger.settle("fetch", "3.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserved", "fetch", Decimal("5.00")),
                ("reserved", "build", Decimal("8.00")),
                ("settled", "fetch", Decimal("3.25")),
                ("released", "build", Decimal("8.00")),
            ],
        )
        self.assertEqual(log[1].balance.available, Decimal("7.00"))
        self.assertIsInstance(log[0], AuditEntry)

    def test_output_is_deterministic(self) -> None:
        first = [e.to_dict() for e in self.run_workflow().audit_log]
        second = [e.to_dict() for e in self.run_workflow().audit_log]
        self.assertEqual(first, second)
        self.assertEqual(
            first[-1],
            {
                "seq": 4,
                "action": "released",
                "step_id": "build",
                "amount": "8.00",
                "balance": {
                    "cap": "20.00",
                    "reserved": "0.00",
                    "settled": "3.25",
                    "released": "9.75",
                    "available": "16.75",
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
