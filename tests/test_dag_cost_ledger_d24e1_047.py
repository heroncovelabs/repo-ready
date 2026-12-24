import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_047 import (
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
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("2.1")), Decimal("2.10"))

    def test_rejects_floats_bools_and_garbage(self) -> None:
        for bad in (0.1, True, None):
            with self.assertRaises(TypeError):
                to_cents(bad)
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


class TestWorkflowCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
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

    def test_reserve_rounds_and_holds_against_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        snap = ledger.reserve("a", "0.105")
        self.assertEqual(snap.reserved, Decimal("0.11"))
        self.assertEqual(snap.available, Decimal("0.89"))
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)

    def test_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, Decimal("1") / Decimal("3"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_settle_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "2.50")
        remainder = ledger.settle("a", "1.75")
        self.assertEqual(remainder, Decimal("0.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("1.75"))
        self.assertEqual(snap.released, Decimal("0.75"))
        self.assertEqual(snap.available, Decimal("3.25"))
        self.assertIs(ledger.step_state("a"), StepState.SETTLED)

    def test_settle_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "2.00")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_released_funds_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("4.00")
        ledger.reserve("a", "1.50")
        self.assertEqual(ledger.release("a"), Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("1.50"))
        self.assertEqual(snap.available, Decimal("4.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("2.00")
        ledger.reserve("a", "1.50")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.51")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "0.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rounding_cannot_sneak_past_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        with self.assertRaises(LedgerError):
            ledger.release("b")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "4.004")
            ledger.settle("fetch", "2.25")
            ledger.release("build")
            return ledger

        ledger = run()
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("3.00")),
                ("reserve", "build", Decimal("4.00")),
                ("settle", "fetch", Decimal("2.25")),
                ("release", "fetch", Decimal("0.75")),
                ("release", "build", Decimal("4.00")),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.25",
                "released": "4.75",
                "available": "7.75",
            },
        )
        self.assertEqual(log, run().audit_log)

    def test_all_amounts_are_decimal(self) -> None:
        ledger = WorkflowCostLedger(7)
        ledger.reserve("a", 3)
        ledger.settle("a", "1.1")
        snap = ledger.snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.released, snap.available):
            self.assertIsInstance(value, Decimal)
        for entry in ledger.audit_log:
            self.assertIsInstance(entry.amount, Decimal)


if __name__ == "__main__":
    unittest.main()
