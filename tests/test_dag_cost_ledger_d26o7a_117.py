import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_117 import (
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
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_bools_and_garbage(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(value=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


class TestReservations(unittest.TestCase):
    def test_reserve_holds_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.reserve("build", "3.333")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("3.33"),
                settled=Decimal("0.00"),
                available=Decimal("6.67"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.RESERVED)

    def test_cent_rounding_keeps_totals_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))
        with self.assertRaises(LedgerError):
            ledger.reserve("d", "0.015")
        ledger.reserve("d", "0.014")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log()), 1)
        with self.assertRaises(LedgerError):
            ledger.step_state("b")

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        snap = ledger.reserve("b", "1.00")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.51")
        ledger.reserve("b", "0.50")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.755")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.76"))
        self.assertEqual(snap.available, Decimal("7.24"))
        self.assertEqual(ledger.released_total, Decimal("1.24"))
        self.assertEqual(ledger.audit_log()[-1].released, Decimal("1.24"))
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        ledger.settle("build", "4.00")
        self.assertEqual(ledger.released_total, Decimal("0.00"))

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")

    def test_settle_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1.00")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "0.10")
        with self.assertRaises(LedgerError):
            ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.released_total, Decimal("3.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "8.5")
            ledger.settle("fetch", "4.25")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log(), second.audit_log())
        log = first.audit_log()
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("8.50"), Decimal("0.00")),
                ("settle", "fetch", Decimal("4.25"), Decimal("0.75")),
                ("release", "build", Decimal("0.00"), Decimal("8.50")),
            ],
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "4.25", "available": "15.75"},
        )

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        ledger.reserve("b", "1")
        self.assertEqual(len(log), 1)


if __name__ == "__main__":
    unittest.main()
