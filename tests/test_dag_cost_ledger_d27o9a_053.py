import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_053 import (
    BalanceSnapshot,
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        entry = ledger.reserve("a", "1.234")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        self.assertEqual(entry.amount, Decimal("1.23"))
        self.assertEqual(ledger.reserve("b", "0.125").amount, Decimal("0.13"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("ten")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "27.35")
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
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5").released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8.50")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("8.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("20.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", -1)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "1")

    def test_reserve_after_settle_or_release_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        self.ledger.reserve("b", "1")
        self.ledger.release("b")
        for step in ("a", "b"):
            with self.assertRaises(InvalidTransitionError):
                self.ledger.reserve(step, "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("ghost")

    def test_double_settle_and_release_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "2")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "2")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("a")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "15")
        ledger.settle("fetch", "3.40")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            [e.balance.to_dict() for e in log],
            [
                {"cap": "25.00", "reserved": "5.00", "settled": "0.00", "available": "20.00"},
                {"cap": "25.00", "reserved": "20.00", "settled": "0.00", "available": "5.00"},
                {"cap": "25.00", "reserved": "15.00", "settled": "3.40", "available": "6.60"},
                {"cap": "25.00", "reserved": "0.00", "settled": "3.40", "available": "21.60"},
            ],
        )

    def test_runs_are_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 4)


if __name__ == "__main__":
    unittest.main()
