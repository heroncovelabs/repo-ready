import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_165 import (
    AuditEntry,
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
        self.assertEqual(to_cents("1.115"), Decimal("1.12"))
        self.assertEqual(to_cents(Decimal("2.345")), Decimal("2.35"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_bools_and_garbage(self) -> None:
        for bad in (0.1, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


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
        self.assertIs(ledger.step_state("build"), StepState.RESERVED)

    def test_cent_rounding_accumulates_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_reserve_up_to_exact_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.004")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget 1.00"):
            ledger.reserve("b", "1.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_over_budget_counts_settled_spend(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.50")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("train", "12.50")
        entry = ledger.settle("train", "7.255")
        self.assertEqual(entry.amount, Decimal("7.26"))
        self.assertEqual(entry.released, Decimal("5.24"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("20.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("7.26"),
                released=Decimal("5.24"),
                available=Decimal("12.74"),
            ),
        )
        self.assertIs(ledger.step_state("train"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        entry = ledger.settle("a", "2")
        self.assertEqual(entry.released, Decimal("0.00"))

    def test_settle_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaisesRegex(LedgerError, "exceeds its reservation"):
            ledger.settle("a", "2.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)


class TestInvalidTransitions(unittest.TestCase):
    def test_settle_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "unreserved step"):
            ledger.settle("ghost", "1")

    def test_release_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "unreserved step"):
            ledger.release("ghost")

    def test_terminal_states_reject_further_actions(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("done", "1")
        ledger.settle("done", "1")
        ledger.reserve("dropped", "1")
        ledger.release("dropped")
        for step in ("done", "dropped"):
            with self.subTest(step=step):
                with self.assertRaisesRegex(LedgerError, "in state"):
                    ledger.settle(step, "0")
                with self.assertRaisesRegex(LedgerError, "in state"):
                    ledger.release(step)
                with self.assertRaises(LedgerError):
                    ledger.reserve(step, "1")
        self.assertEqual(len(ledger.audit_log), 4)


class TestAuditLog(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "2")
        ledger.reserve("build", "5")
        ledger.settle("fetch", "1.5")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self._run().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[2],
            AuditEntry(
                seq=3,
                action="settle",
                step_id="fetch",
                amount=Decimal("1.50"),
                released=Decimal("0.50"),
                balance=BalanceSnapshot(
                    cap=Decimal("10.00"),
                    reserved=Decimal("5.00"),
                    settled=Decimal("1.50"),
                    released=Decimal("0.50"),
                    available=Decimal("3.50"),
                ),
            ),
        )
        self.assertEqual(log[-1].balance.available, Decimal("8.50"))

    def test_deterministic_across_runs(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)
        self.assertEqual(
            self._run().snapshot().as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "1.50",
                "released": "5.50",
                "available": "8.50",
            },
        )

    def test_audit_log_is_read_only_view(self) -> None:
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
