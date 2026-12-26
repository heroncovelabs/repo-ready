import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_180 import (
    AuditEntry,
    BalanceSnapshot,
    BudgetExceededError,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "10.005"), Decimal("10.01"))
        self.assertEqual(to_cents("x", "10.004"), Decimal("10.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_ledger_rounds_inputs(self) -> None:
        ledger = WorkflowCostLedger("100.004")
        ledger.reserve("a", "33.335")
        ledger.settle("a", "33.334")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("100.00"))
        self.assertEqual(snap.settled, Decimal("33.33"))
        self.assertEqual(snap.released, Decimal("0.01"))
        self.assertEqual(snap.available, Decimal("66.67"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)

    def test_rejects_non_finite_and_garbage(self) -> None:
        for bad in ("NaN", "Infinity", "abc"):
            with self.assertRaises(LedgerError):
                to_cents("x", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("build", "20.00")
        snap = ledger.settle("build", "12.75")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("50.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("12.75"),
                released=Decimal("7.25"),
                available=Decimal("37.25"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))

    def test_zero_settlement_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("6.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_refund_frees_budget_for_later_steps(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.reserve("a", "10.00")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("b", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")
        self.assertEqual(self.ledger.snapshot().reserved, Decimal("5.00"))

    def test_reusing_settled_step_id_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")

    def test_releasing_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")

    def test_release_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")


class TestSnapshotsAndAudit(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("build")
        return ledger

    def test_audit_log_is_ordered(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.50"), Decimal("1.50")),
                ("release", "build", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(log[1].balance.available, Decimal("10.00"))
        self.assertEqual(log[-1].balance.available, Decimal("21.50"))

    def test_runs_are_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(first.snapshot(), second.snapshot())

    def test_snapshot_as_dict(self) -> None:
        self.assertEqual(
            self.run_workflow().snapshot().as_dict(),
            {
                "cap": "25.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "21.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(len(ledger.audit_log), 4)

    def test_all_balances_are_decimal(self) -> None:
        snap = self.run_workflow().snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.released, snap.available):
            self.assertIsInstance(value, Decimal)


if __name__ == "__main__":
    unittest.main()
