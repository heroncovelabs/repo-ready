import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_165 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def _snapshot(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.reserve("build", "1.005"), Decimal("1.01"))
        self.assertEqual(ledger.reserve("test", Decimal("0.004")), Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), _snapshot("10.01", "1.01", "0.00", "9.00"))

    def test_many_small_charges_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
            ledger.settle(f"step-{index}", "0.10")
        self.assertEqual(ledger.snapshot(), _snapshot("1.00", "0.00", "1.00", "0.00"))

    def test_rejects_float_and_bool_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("build", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("build", True)

    def test_rejects_non_finite_or_malformed_amounts(self) -> None:
        ledger = WorkflowCostLedger(10)
        for bad in ("NaN", "Infinity", "ten"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("build", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        released = ledger.settle("build", "27.35")
        self.assertEqual(released, Decimal("12.65"))
        self.assertEqual(ledger.snapshot(), _snapshot("100.00", "0.00", "27.35", "72.65"))

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2.50")
        self.assertEqual(ledger.settle("lint", "0"), Decimal("2.50"))
        self.assertEqual(ledger.snapshot(), _snapshot("5.00", "0.00", "0.00", "5.00"))

    def test_release_frees_hold_without_charge(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("deploy", "3")
        self.assertEqual(ledger.release("deploy"), Decimal("3.00"))
        self.assertEqual(ledger.snapshot(), _snapshot("5.00", "0.00", "0.00", "5.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "10")
        ledger.settle("build", "4")
        self.assertEqual(ledger.reserve("test", "6"), Decimal("6.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_actual_above_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "2.01")
        self.assertEqual(ledger.snapshot(), _snapshot("10.00", "2.00", "0.00", "8.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("build", "30.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("test", "20.01")
        self.assertEqual(ledger.snapshot(), _snapshot("50.00", "30.00", "0.00", "20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("build", "30.00")
        ledger.reserve("test", "20.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "8")
        ledger.settle("build", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("test", "2.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(LedgerError):
            ledger.reserve("build", "-0.01")
        ledger.reserve("build", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "-0.001")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("build", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("build", "1")

    def test_reserving_reconciled_step_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("build", "1")
        ledger.settle("build", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("build", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(LedgerError):
            ledger.settle("build", "1")
        with self.assertRaises(LedgerError):
            ledger.release("build")

    def test_double_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("build", "3")
        ledger.settle("build", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "1")
        with self.assertRaises(LedgerError):
            ledger.release("build")

    def test_settling_released_step_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("build", "3")
        ledger.release("build")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_balances(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("build", "8")
        ledger.reserve("test", "5")
        ledger.settle("build", "6.50")
        ledger.release("test")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "build", Decimal("8.00"), Decimal("0.00"),
                           _snapshot("20.00", "8.00", "0.00", "12.00")),
                AuditEntry(2, "reserve", "test", Decimal("5.00"), Decimal("0.00"),
                           _snapshot("20.00", "13.00", "0.00", "7.00")),
                AuditEntry(3, "settle", "build", Decimal("6.50"), Decimal("1.50"),
                           _snapshot("20.00", "5.00", "6.50", "8.50")),
                AuditEntry(4, "release", "test", Decimal("0.00"), Decimal("5.00"),
                           _snapshot("20.00", "0.00", "6.50", "13.50")),
            ),
        )

    def test_identical_operations_produce_identical_output(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("12.34")
            ledger.reserve("a", "4.567")
            ledger.reserve("b", "1")
            ledger.settle("a", "3.333")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("build", "1")
        log = ledger.audit_log
        ledger.settle("build", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log), 2)


if __name__ == "__main__":
    unittest.main()
