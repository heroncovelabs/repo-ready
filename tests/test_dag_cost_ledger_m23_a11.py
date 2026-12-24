import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_a11 import (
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

    def test_rejects_negative_float_and_garbage(self) -> None:
        for bad in ("-0.01", -1, 1.5, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_sub_cent_amounts_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(3):
            ledger.reserve(f"s{i}", "0.333")
            ledger.settle(f"s{i}", "0.3333")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))
        self.assertEqual(snap.reserved, Decimal("0.00"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("plan", "4.00")
        remainder = ledger.settle("plan", "2.755")
        self.assertEqual(remainder, Decimal("1.24"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )
        self.assertEqual(ledger.step_state("plan"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.released, snap.available),
                         (Decimal("0.00"), Decimal("3.00"), Decimal("5.00")))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("c"))
        self.assertEqual(len(ledger.audit_log), 2)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "7.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "10")
            ledger.settle("fetch", "3.50")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00")),
                ("reserve", "build", Decimal("10.00")),
                ("settle", "fetch", Decimal("3.50")),
                ("release_remainder", "fetch", Decimal("1.50")),
                ("release", "build", Decimal("10.00")),
            ],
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


if __name__ == "__main__":
    unittest.main()
