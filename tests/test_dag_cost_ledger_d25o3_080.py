import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_080 import (
    BalanceSnapshot,
    BudgetExceededError,
    InvalidTransitionError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        entry = ledger.reserve("build", Decimal("1.234"))
        self.assertEqual(entry.amount, Decimal("1.23"))
        ledger.reserve("test", "0.125")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("1.36"))
        self.assertEqual(snap.available, Decimal("8.65"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertEqual(str(snap.available), "0.00")

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_invalid_and_non_finite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("abc")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("fetch", "40.00")
        entry = ledger.settle("fetch", "27.35")
        self.assertEqual(entry.amount, Decimal("27.35"))
        self.assertEqual(entry.released, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                available=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.released_total, Decimal("12.65"))
        self.assertEqual(ledger.step_state("fetch"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", "3").released, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("4.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.released_total, Decimal("4.50"))

    def test_actual_above_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        ledger.reserve("b", "20.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "6")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4.00")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        with self.assertRaises(ValueError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("ghost", "1")

    def test_settle_twice_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")

    def test_settle_or_release_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("a")

    def test_release_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("ghost")

    def test_rejected_operations_leave_no_audit_entry(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("ghost", "1")
        self.assertEqual(self.ledger.audit_log, ())


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "7")
        ledger.settle("a", "4.25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            [e.balance.as_dict() for e in log],
            [
                {"cap": "20.00", "reserved": "5.00", "settled": "0.00", "available": "15.00"},
                {"cap": "20.00", "reserved": "12.00", "settled": "0.00", "available": "8.00"},
                {"cap": "20.00", "reserved": "7.00", "settled": "4.25", "available": "8.75"},
                {"cap": "20.00", "reserved": "0.00", "settled": "4.25", "available": "15.75"},
            ],
        )

    def test_replay_is_deterministic(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.005")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_snapshot_values_are_decimal(self) -> None:
        snap = WorkflowCostLedger(3).snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)
        self.assertEqual(snap.as_dict()["cap"], "3.00")


if __name__ == "__main__":
    unittest.main()
