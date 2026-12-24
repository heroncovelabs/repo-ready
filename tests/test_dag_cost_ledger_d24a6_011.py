import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_011 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def _snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.005")
        ledger.reserve("b", Decimal("1.234"))
        self.assertEqual(ledger.snapshot(), _snap("10.00", "1.24", "0.00", "8.76"))
        self.assertEqual(str(ledger.snapshot().reserved), "1.24")

    def test_repeated_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, Decimal(1) / Decimal(3))
        self.assertEqual(ledger.snapshot(), _snap("1.00", "0.99", "0.00", "0.01"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)  # type: ignore[arg-type]
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]

    def test_invalid_and_non_finite_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "ten")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        balance = ledger.settle("build", "25.505")
        self.assertEqual(balance, _snap("100.00", "0.00", "25.51", "74.49"))
        self.assertEqual(ledger.total_released, Decimal("14.49"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("14.49"))

    def test_overage_within_available_budget_is_charged(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        balance = ledger.settle("a", "30")
        self.assertEqual(balance, _snap("50.00", "0.00", "30.00", "20.00"))
        self.assertEqual(ledger.total_released, Decimal("0.00"))

    def test_overage_beyond_available_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.reserve("b", "25")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "25.01")
        self.assertEqual(ledger.snapshot(), _snap("50.00", "45.00", "0.00", "5.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.50")
        balance = ledger.release("a")
        self.assertEqual(balance, _snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.total_released, Decimal("3.50"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), _snap("10.00", "6.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")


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

    def test_settling_twice_or_after_release_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        with self.assertRaises(LedgerError):
            ledger.release("b")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "4.25")
        ledger.release("build")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("4.25"), Decimal("0.75")),
                ("release", "build", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(log[1].balance, _snap("20.00", "15.00", "0.00", "5.00"))
        self.assertEqual(
            log[-1].balance.to_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "4.25", "available": "15.75"},
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
