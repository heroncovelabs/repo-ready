import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_059 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("build", "0.125")
        ledger.reserve("test", Decimal("0.124"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_sums_are_exact_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_floats_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        snap = ledger.settle("build", "25.50")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.50"),
                released=Decimal("14.50"),
                available=Decimal("74.50"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        snap = ledger.settle("a", "10")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settlement_rounds_actual_to_cents(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        snap = ledger.settle("a", "1.335")
        self.assertEqual(snap.settled, Decimal("1.34"))
        self.assertEqual(snap.released, Decimal("0.66"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_settling_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "3.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.release("ghost")

    def test_settle_or_release_after_terminal_state_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already released"):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("build", "20")
        ledger.settle("fetch", "7.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_balances(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("10.00")),
                ("reserve", "build", Decimal("20.00")),
                ("settle", "fetch", Decimal("7.25")),
                ("release", "fetch", Decimal("2.75")),
                ("release", "build", Decimal("20.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[1].balance.available, Decimal("20.00"))
        self.assertEqual(log[-1].balance.as_dict(), {
            "cap": "50.00",
            "reserved": "0.00",
            "settled": "7.25",
            "released": "22.75",
            "available": "42.75",
        })

    def test_output_is_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(
            [e.as_dict() for e in first.audit_log],
            [e.as_dict() for e in second.audit_log],
        )

    def test_audit_log_is_read_only_view(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
