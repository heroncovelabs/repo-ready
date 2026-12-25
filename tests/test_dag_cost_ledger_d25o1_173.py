import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_173 import (
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("x", "1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_repeated_small_holds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(LedgerError):
            to_cents("x", "abc")
        with self.assertRaises(LedgerError):
            to_cents("x", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "25.555")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.56"),
                released=Decimal("14.44"),
                available=Decimal("74.44"),
            ),
        )
        self.assertEqual(ledger.state("build"), StepState.SETTLED)

    def test_full_settlement_releases_zero(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("s", "10")
        snap = ledger.settle("s", "10")
        self.assertEqual(snap.settled, Decimal("10.00"))
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("s", "4")
        snap = ledger.release("s")
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.state("s"), StepState.RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.settle("a", "30")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "20.01")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_and_complete(self) -> None:
        log = self._run().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "train", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.50")),
                (4, "release", "fetch", Decimal("1.50")),
                (5, "release", "train", Decimal("10.00")),
            ],
        )
        self.assertEqual(
            log[2].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "11.50",
                "settled": "3.50",
                "released": "0.00",
                "available": "5.00",
            },
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "16.50",
            },
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)


if __name__ == "__main__":
    unittest.main()
