import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_223 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        for bad in (0.1, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        entry = ledger.settle("build", "2.755")
        self.assertEqual(entry.amount, Decimal("2.76"))
        self.assertEqual(entry.released, Decimal("1.24"))
        self.assertEqual(ledger.released_usd, Decimal("1.24"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                available=Decimal("7.24"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "1.50")
        entry = ledger.release("lint")
        self.assertEqual(entry.released, Decimal("1.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        self.assertIs(ledger.step_state("lint"), StepState.RELEASED)

    def test_freed_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "3")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.41")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.60"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.90")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.11")
        ledger.reserve("b", "0.10")

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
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
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_or_release_after_completion_rejected(self) -> None:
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
            ledger.settle("b", "0")


class TestAuditLog(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "2")
        ledger.reserve("build", "5")
        ledger.settle("fetch", "1.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = [entry.to_dict() for entry in self._run().audit_log]
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e["action"], e["step_id"]) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[2],
            {
                "seq": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "1.25",
                "released": "0.75",
                "balance": {
                    "cap": "10.00",
                    "reserved": "5.00",
                    "settled": "1.25",
                    "available": "3.75",
                },
            },
        )
        self.assertEqual(log[3]["balance"]["available"], "8.75")

    def test_identical_runs_are_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)


if __name__ == "__main__":
    unittest.main()
