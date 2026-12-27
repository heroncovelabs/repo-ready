import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_165 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_bools_and_garbage(self) -> None:
        for value in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(value=value):
                with self.assertRaises(LedgerError):
                    to_cents(value)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


class TestWorkflowCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("100")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(Decimal("100.00"), Decimal("0.00"), Decimal("0.00"), Decimal("100.00")),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_rejects_invalid_cap(self) -> None:
        for cap in ("-1", 10.0):
            with self.subTest(cap=cap):
                with self.assertRaises(LedgerError):
                    WorkflowCostLedger(cap)

    def test_reserve_rounds_to_cents_and_holds_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.333")
        snap = ledger.reserve("b", "3.335")
        self.assertEqual(snap.reserved, Decimal("6.67"))
        self.assertEqual(snap.available, Decimal("3.33"))

    def test_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "20")
        snap = ledger.settle("fetch", "12.345")
        self.assertEqual(
            snap.as_dict(),
            {"cap": "50.00", "reserved": "0.00", "settled": "12.35", "available": "37.65"},
        )
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.amount, Decimal("12.35"))
        self.assertEqual(entry.released, Decimal("7.65"))

    def test_settle_full_hold_and_zero_charge(self) -> None:
        ledger = WorkflowCostLedger("30")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        ledger.settle("a", "10")
        snap = ledger.settle("b", "0")
        self.assertEqual(snap.settled, Decimal("10.00"))
        self.assertEqual(snap.available, Decimal("20.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("10.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.audit_log[-1].action, "release")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("4.00"))

    def test_refuses_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")

    def test_rejects_negative_amounts(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_rejects_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_rejects_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("100")
            ledger.reserve("plan", "10")
            ledger.reserve("build", "40")
            ledger.settle("plan", "9.99")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            [(e.seq, e.action, e.step_id) for e in first.audit_log],
            [(1, "reserve", "plan"), (2, "reserve", "build"), (3, "settle", "plan"), (4, "release", "build")],
        )
        self.assertEqual(first.audit_log[1].snapshot.available, Decimal("50.00"))
        self.assertEqual(
            first.snapshot().as_dict(),
            {"cap": "100.00", "reserved": "0.00", "settled": "9.99", "available": "90.01"},
        )


if __name__ == "__main__":
    unittest.main()
