import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_098 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestAmounts(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.005")
        ledger.reserve("b", "0.0049")
        ledger.reserve("c", Decimal("1.235"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.25"))
        self.assertEqual(snap.available, Decimal("8.75"))
        self.assertEqual(str(snap.cap), "10.00")

    def test_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", Decimal("-1"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        self.assertEqual(ledger.audit_log, ())


class TestReservations(unittest.TestCase):
    def test_refuses_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "3.335")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("20.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("3.34"),
                released=Decimal("1.66"),
                available=Decimal("16.66"),
            ),
        )
        self.assertEqual(ledger.step_state("a"), "settled")

    def test_full_charge_releases_zero(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2.50")
        snap = ledger.release("a")
        self.assertEqual(snap.released, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("a"), "released")


class TestInvalidTransitions(unittest.TestCase):
    def test_settle_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_settle_above_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.step_state("a"), "reserved")

    def test_closed_steps_cannot_transition(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        before = ledger.snapshot()
        for action in (
            lambda: ledger.settle("a", "1"),
            lambda: ledger.release("a"),
            lambda: ledger.settle("b", "1"),
            lambda: ledger.release("b"),
        ):
            with self.assertRaises(LedgerError):
                action()
        self.assertEqual(ledger.snapshot(), before)


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "4")
        ledger.reserve("build", "3")
        ledger.settle("fetch", "2.50")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("4.00")),
                (2, "reserve", "build", Decimal("3.00")),
                (3, "settle", "fetch", Decimal("2.50")),
                (4, "release", "fetch", Decimal("1.50")),
                (5, "release", "build", Decimal("3.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[1].balance.available, Decimal("3.00"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.50",
                "released": "4.50",
                "available": "7.50",
            },
        )

    def test_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_rejected_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
