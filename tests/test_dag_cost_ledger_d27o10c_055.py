import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_055 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", "0.1249")
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "9.76"))

    def test_repeated_tenths_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_snapshot_values_are_decimals(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 2)
        snapshot = ledger.snapshot()
        for value in (snapshot.cap, snapshot.reserved, snapshot.settled, snapshot.available):
            self.assertIsInstance(value, Decimal)
        self.assertEqual(
            snapshot.as_dict(),
            {"cap": "5.00", "reserved": "2.00", "settled": "0.00", "available": "3.00"},
        )

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("plan", "40")
        balance = ledger.settle("plan", "12.345")
        self.assertEqual(balance, snap("100.00", "0.00", "12.35", "87.65"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.amount, Decimal("12.35"))
        self.assertEqual(entry.released, Decimal("27.65"))
        self.assertIs(ledger.step_state("plan"), StepState.SETTLED)

    def test_full_and_zero_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "4")
        ledger.settle("b", "0")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "4.00", "6.00"))

    def test_release_frees_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        ledger.release("a")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("7.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "5")
        ledger.reserve("b", "5")
        self.assertEqual(ledger.snapshot(), snap("10.00", "5.00", "5.00", "0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "3.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "negative"):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "negative"):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "negative"):
            ledger.settle("a", "-1")

    def test_invalid_decimal_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.release("ghost")

    def test_settled_or_released_steps_cannot_transition(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.release("a")
        with self.assertRaisesRegex(LedgerError, "already released"):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "8")
        ledger.settle("a", "4.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            [e.balance for e in log],
            [
                snap("20.00", "5.00", "0.00", "15.00"),
                snap("20.00", "13.00", "0.00", "7.00"),
                snap("20.00", "8.00", "4.50", "7.50"),
                snap("20.00", "0.00", "4.50", "15.50"),
            ],
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple[object, ...]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.115")
            return ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
