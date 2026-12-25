import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_180 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_negatives_and_garbage(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity", "-0.01", -1):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestReservations(unittest.TestCase):
    def test_reserve_holds_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "3.333")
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

    def test_cent_rounding_sums_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
        self.assertEqual(ledger.available, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))

    def test_over_budget_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "4")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_negative_zero_and_invalid_inputs(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.004")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-5")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("train", "12.50")
        entry = ledger.settle("train", "7.255")
        self.assertEqual(entry.amount, Decimal("7.26"))
        self.assertEqual(entry.released, Decimal("5.24"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "7.26",
                "released": "5.24",
                "available": "12.74",
            },
        )
        record = ledger.step("train")
        self.assertEqual(record.state, "settled")
        self.assertEqual((record.charge, record.released), (Decimal("7.26"), Decimal("5.24")))

    def test_full_charge_and_zero_charge(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.settle("a", "3").released, Decimal("0.00"))
        self.assertEqual(ledger.settle("b", "0").released, Decimal("2.00"))
        self.assertEqual(ledger.available, Decimal("7.00"))

    def test_rejects_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.step("a").state, "reserved")

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_rejects_negative_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")


class TestTransitions(unittest.TestCase):
    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.step("a").state, "released")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        with self.assertRaises(LedgerError):
            ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "10")
        ledger.reserve("build", "30")
        ledger.settle("fetch", "8.40")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount, e.released) for e in log],
            [
                (1, "reserve", "fetch", Decimal("10.00"), Decimal("0.00")),
                (2, "reserve", "build", Decimal("30.00"), Decimal("0.00")),
                (3, "settle", "fetch", Decimal("8.40"), Decimal("1.60")),
                (4, "release", "build", Decimal("0.00"), Decimal("30.00")),
            ],
        )
        self.assertEqual(
            [str(e.snapshot.available) for e in log],
            ["90.00", "60.00", "61.60", "91.60"],
        )

    def test_snapshots_are_deterministic(self) -> None:
        first, second = self.run_workflow(), self.run_workflow()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
