import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_141 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(Decimal("2.345")), Decimal("2.35"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_negatives_and_garbage(self) -> None:
        for bad in (0.1, True, None, "-0.01", Decimal("-1"), "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]


class TestReserve(unittest.TestCase):
    def test_reservation_holds_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "3.333")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("3.33"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("6.67"),
            ),
        )
        self.assertIs(ledger.step_state("fetch"), StepState.RESERVED)

    def test_cent_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.10")
        ledger.reserve("c", "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.51")
        ledger.reserve("b", "0.50")

    def test_rejects_duplicate_and_negative_reservations(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "-0.01")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")


class TestSettleAndRelease(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("train", "4.00")
        entry = ledger.settle("train", "2.755")
        self.assertEqual(entry.amount, Decimal("2.76"))
        self.assertEqual(entry.released, Decimal("1.24"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.76",
                "released": "1.24",
                "available": "7.24",
            },
        )
        self.assertIs(ledger.step_state("train"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        entry = ledger.settle("a", "1.00")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))
        self.assertEqual(ledger.snapshot().released, Decimal("2.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        ledger.reserve("b", "1.00")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "0.50")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "6.00")
        ledger.settle("a", "2.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount, e.released) for e in log],
            [
                (1, "reserve", "a", Decimal("3.00"), Decimal("0.00")),
                (2, "reserve", "b", Decimal("2.00"), Decimal("0.00")),
                (3, "settle", "a", Decimal("2.50"), Decimal("0.50")),
                (4, "release", "b", Decimal("0.00"), Decimal("2.00")),
            ],
        )
        self.assertEqual(
            [e.balance.available for e in log],
            [Decimal("7.00"), Decimal("5.00"), Decimal("5.50"), Decimal("7.50")],
        )
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("8")
            ledger.reserve("x", "1.115")
            ledger.settle("x", "0.333")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.50")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
