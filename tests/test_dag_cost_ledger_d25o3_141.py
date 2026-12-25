import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_141 import (
    STATE_RELEASED,
    STATE_RESERVED,
    STATE_SETTLED,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_small_amounts_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_float_and_non_finite(self) -> None:
        for bad in (0.1, True, "NaN", "Infinity", "abc", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("b", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("b", Decimal("-0.50"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        entry = ledger.settle("build", "2.555")
        self.assertEqual(entry.amount, Decimal("2.56"))
        self.assertEqual(entry.released, Decimal("1.44"))
        self.assertEqual(ledger.released_usd, Decimal("1.44"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                available=Decimal("7.44"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), STATE_SETTLED)

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        entry = ledger.settle("a", "5.00")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3.25")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("3.25"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("a"), STATE_RELEASED)

    def test_released_budget_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.99")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.02")
        ledger.reserve("b", "0.01")

    def test_settlement_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), STATE_RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_refused(self) -> None:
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
    def test_entries_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "1.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            [e.snapshot.as_dict() for e in log],
            [
                {"cap": "10.00", "reserved": "4.00", "settled": "0.00", "available": "6.00"},
                {"cap": "10.00", "reserved": "7.00", "settled": "0.00", "available": "3.00"},
                {"cap": "10.00", "reserved": "3.00", "settled": "1.50", "available": "5.50"},
                {"cap": "10.00", "reserved": "0.00", "settled": "1.50", "available": "8.50"},
            ],
        )
        self.assertEqual(ledger.released_usd, Decimal("5.50"))

    def test_identical_runs_are_deterministic(self) -> None:
        def run() -> list:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("x", "7.777")
            ledger.settle("x", "3.333")
            return [(e.seq, e.action, e.amount, e.released, e.snapshot) for e in ledger.audit_log]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
