import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_005 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, Decimal("0.1"))
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.00", "0.30", "0.00"))

    def test_rounded_inputs_are_used_for_balances(self) -> None:
        ledger = WorkflowCostLedger("10.004")
        ledger.reserve("a", "3.335")
        self.assertEqual(ledger.snapshot(), snap("10.00", "3.34", "0.00", "6.66"))

    def test_floats_and_non_numbers_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(LedgerError):
            to_cents("x", "ten")
        with self.assertRaises(LedgerError):
            to_cents("x", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.35")
        self.assertEqual(balance, snap("100.00", "0.00", "27.35", "72.65"))
        self.assertEqual(ledger.released_usd, Decimal("12.65"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_settle_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.settle("a", "20")
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), snap("50.00", "0.00", "20.00", "30.00"))

    def test_zero_charge_is_full_refund(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.settle("a", "0")
        self.assertEqual(ledger.released_usd, Decimal("20.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("50.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        balance = ledger.release("a")
        self.assertEqual(balance, snap("50.00", "0.00", "0.00", "50.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_freed_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "4.00", "0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.51")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.50", "0.00", "2.50"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)
        self.assertEqual(ledger.snapshot(), snap("100.00", "10.00", "0.00", "90.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settled_or_released_step_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        for action in (lambda: ledger.settle("a", "1"), lambda: ledger.release("a")):
            with self.assertRaises(LedgerError):
                action()
        for action in (lambda: ledger.settle("b", "1"), lambda: ledger.release("b")):
            with self.assertRaises(LedgerError):
                action()
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "1.00", "9.00"))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_carry_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "8")
        ledger.settle("a", "3.25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("8.00"), Decimal("0.00")),
                ("settle", "a", Decimal("3.25"), Decimal("1.75")),
                ("release", "b", Decimal("0.00"), Decimal("8.00")),
            ],
        )
        self.assertEqual(log[1].balance, snap("20.00", "13.00", "0.00", "7.00"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.25", "available": "16.75"},
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple[object, ...]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "4.445")
            ledger.settle("x", "1.005")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
