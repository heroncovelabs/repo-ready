import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_136 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "1.235"), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.30", "0.00", "0.00"))
        for step in ("a", "b", "c"):
            ledger.settle(step, "0.1")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.00", "0.30", "0.00"))

    def test_sub_cent_amounts_are_rounded_on_entry(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.333")
        ledger.settle("a", "1.115")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "1.12", "8.88"))
        self.assertEqual(ledger.released_total, Decimal("2.21"))

    def test_rejects_floats_bools_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("abc")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "25.50")
        self.assertEqual(balance, snap("100.00", "0.00", "25.50", "74.50"))
        self.assertEqual(ledger.released_total, Decimal("14.50"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("14.50"))
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "10.00", "0.00"))
        self.assertEqual(ledger.released_total, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.release("a")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.released_total, Decimal("4.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot(), snap("10.00", "4.00", "6.00", "0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "20.00"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_refuses_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", Decimal("-1"))

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_settling_or_releasing_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_rejects_transitions_out_of_terminal_states(self) -> None:
        ledger = WorkflowCostLedger("10")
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
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "1.00", "9.00"))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "12")
            ledger.settle("fetch", "3.25")
            ledger.release("train")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("12.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.25"), Decimal("1.75")),
                ("release", "train", Decimal("0.00"), Decimal("12.00")),
            ],
        )
        self.assertEqual(log[1].balance, snap("20.00", "17.00", "0.00", "3.00"))
        self.assertEqual(
            log[-1].balance.to_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.25", "available": "16.75"},
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
