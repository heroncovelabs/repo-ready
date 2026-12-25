import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_153 import (
    BalanceSnapshot,
    BudgetExceededError,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_whole_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.125"), Decimal("1.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_three_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            to_cents(True)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)  # type: ignore[arg-type]

    def test_rejects_negative_and_non_finite(self) -> None:
        for bad in ("-0.01", "NaN", "Infinity", "abc"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestReservationsAndSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.755")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                available=Decimal("7.24"),
            ),
        )
        self.assertEqual(ledger.released_total, Decimal("1.24"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.24"))
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "5")
        ledger.settle("s", "5")
        self.assertEqual(ledger.released_total, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("lint", "3.50")
        snap = ledger.release("lint")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.released_total, Decimal("3.50"))
        self.assertIs(ledger.step_state("lint"), StepState.RELEASED)

    def test_released_funds_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudgetRefusal(unittest.TestCase):
    def test_reservation_past_cap_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")

    def test_reserving_a_finished_step_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "unreserved"):
            self.ledger.settle("ghost", "1")

    def test_releasing_unreserved_step_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "unreserved"):
            self.ledger.release("ghost")

    def test_double_settle_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "state settled"):
            self.ledger.settle("a", "1")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.release("a")
        with self.assertRaisesRegex(LedgerError, "state released"):
            self.ledger.settle("a", "1")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.50")
        self.ledger.reserve("b", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "-0.01")


class TestSnapshotsAndAudit(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "8")
        ledger.settle("fetch", "3.25")
        ledger.release("build")
        return ledger

    def test_audit_log_is_ordered(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("8.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.25"), Decimal("1.75")),
                ("release", "build", Decimal("0.00"), Decimal("8.00")),
            ],
        )
        self.assertEqual(log[1].balance.reserved, Decimal("13.00"))
        self.assertEqual(log[1].balance.available, Decimal("7.00"))

    def test_snapshots_are_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.25", "available": "16.75"},
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log), len(log))

    def test_all_balance_values_are_decimal(self) -> None:
        snap = self.run_workflow().snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)


if __name__ == "__main__":
    unittest.main()
