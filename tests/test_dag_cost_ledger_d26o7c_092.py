import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_092 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", "0.124")
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "9.76"))

    def test_repeated_thirds_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, Decimal(1) / Decimal(3))
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.99", "0.00", "0.01"))
        ledger.reserve("d", "0.01")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_values_are_decimal_with_cent_exponent(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 2)
        balance = ledger.snapshot()
        for value in (balance.cap, balance.reserved, balance.settled, balance.available):
            self.assertIsInstance(value, Decimal)
            self.assertEqual(value.as_tuple().exponent, -2)

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.35")
        self.assertEqual(balance, snap("100.00", "0.00", "27.35", "72.65"))
        self.assertEqual(ledger.released_total, Decimal("12.65"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        self.assertEqual(ledger.released_total, Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "4.00", "6.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.00", "3.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        balance = ledger.release("a")
        self.assertEqual(balance, snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.released_total, Decimal("6.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget 20.00"):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_non_numeric_and_non_finite_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "has no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already released"):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            log[2].to_dict(),
            {
                "sequence": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "3.50",
                "released": "1.50",
                "balance": {
                    "cap": "20.00",
                    "reserved": "10.00",
                    "settled": "3.50",
                    "available": "6.50",
                },
            },
        )
        self.assertEqual(log[-1].balance, snap("20.00", "0.00", "3.50", "16.50"))

    def test_log_is_deterministic_and_read_only(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(
            [e.to_dict() for e in first.audit_log], [e.to_dict() for e in second.audit_log]
        )
        self.assertIsInstance(first.audit_log, tuple)

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
