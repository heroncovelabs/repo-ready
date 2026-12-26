import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_065 import (
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_negative_float_bool_and_garbage(self) -> None:
        for bad in ("-0.01", 0.1, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_fresh_ledger_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_exact_cent_arithmetic_has_no_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_amounts_are_rounded_to_cents_on_reserve_and_settle(self) -> None:
        ledger = WorkflowCostLedger("1.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("1.01"))
        ledger.reserve("a", "0.333")
        ledger.settle("a", "0.125")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.13"))
        self.assertEqual(snap.released, Decimal("0.20"))
        self.assertEqual(snap.available, Decimal("0.88"))

    def test_partial_refund_on_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("extract", "40.00")
        snap = ledger.settle("extract", "27.35")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("27.35"))
        self.assertEqual(snap.released, Decimal("12.65"))
        self.assertEqual(snap.available, Decimal("72.65"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))

    def test_settle_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_over_budget_reservation_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_still_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("missing", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("missing")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "1")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("50")
            ledger.reserve("fetch", "10")
            ledger.reserve("build", "20")
            ledger.settle("fetch", "7.50")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("10.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("20.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("7.50"), Decimal("2.50")),
                ("release", "build", Decimal("0.00"), Decimal("20.00")),
            ],
        )
        self.assertEqual(
            log[-1].balance.to_dict(),
            {
                "cap": "50.00",
                "reserved": "0.00",
                "settled": "7.50",
                "released": "22.50",
                "available": "42.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
