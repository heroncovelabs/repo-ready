import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_065 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        self.assertEqual(ledger.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(ledger.reserve("b", Decimal("0.124")), Decimal("0.12"))
        self.assertEqual(ledger.snapshot().available, Decimal("9.76"))

    def test_repeated_small_amounts_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "ten")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        remainder = ledger.settle("build", "27.35")
        self.assertEqual(remainder, Decimal("12.65"))
        self.assertEqual(ledger.released_usd, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                available=Decimal("72.65"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_freed_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        self.assertEqual(ledger.reserve("b", "4"), Decimal("4.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.001")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")
        self.assertIs(self.ledger.step_state("a"), StepState.RESERVED)

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_and_release_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")

    def test_actual_above_hold_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "5.01")
        self.assertEqual(self.ledger.snapshot().reserved, Decimal("5.00"))

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "build", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.50")),
                (4, "release", "fetch", Decimal("1.50")),
                (5, "release", "build", Decimal("10.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(
            log[2].balance.to_dict(),
            {"cap": "20.00", "reserved": "10.00", "settled": "3.50", "available": "6.50"},
        )
        self.assertEqual(
            log[-1].balance.to_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.50", "available": "16.50"},
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
