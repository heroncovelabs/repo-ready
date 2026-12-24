import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_b11 import (
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_small_amounts_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"step-{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(0.1)
        with self.assertRaises(TypeError):
            to_cents(True)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)

    def test_rejects_negative_malformed_and_non_finite(self) -> None:
        for bad in ("-0.01", Decimal("-5"), "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        entry = ledger.settle("fetch", "2.555")
        self.assertEqual(entry.amount, Decimal("2.56"))
        self.assertEqual(entry.released, Decimal("1.44"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.56",
                "released": "1.44",
                "available": "7.44",
            },
        )
        self.assertIs(ledger.step_state("fetch"), StepState.SETTLED)

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        entry = ledger.settle("a", "5.00")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.50")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("2.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.available, Decimal("3.00"))
        self.assertEqual(snap.released, Decimal("2.50"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "3.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "3.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10.00")

    def test_duplicate_reservation(self) -> None:
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")

    def test_reserve_after_release_is_duplicate(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")

    def test_settle_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settle_twice(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")

    def test_settle_after_release(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "0.50")

    def test_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("b", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "-0.50")

    def test_empty_step_id(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1.00")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("plan", "5.00")
        ledger.reserve("build", "8.00")
        ledger.settle("plan", "4.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount, e.released) for e in log],
            [
                (1, "reserve", "plan", Decimal("5.00"), Decimal("0.00")),
                (2, "reserve", "build", Decimal("8.00"), Decimal("0.00")),
                (3, "settle", "plan", Decimal("4.25"), Decimal("0.75")),
                (4, "release", "build", Decimal("0.00"), Decimal("8.00")),
            ],
        )
        self.assertEqual(
            [e.snapshot.available for e in log],
            [Decimal("15.00"), Decimal("7.00"), Decimal("7.75"), Decimal("15.75")],
        )

    def test_replay_is_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(first.snapshot().as_dict(), second.snapshot().as_dict())


if __name__ == "__main__":
    unittest.main()
