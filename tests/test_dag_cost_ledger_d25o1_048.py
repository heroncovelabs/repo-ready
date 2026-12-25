import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_048 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("plan", "1.115")
        ledger.reserve("build", Decimal("2.224"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "3.34", "0.00", "0.00", "6.67"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
            ledger.settle(f"step-{index}", "0.10")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00", "0.00"))

    def test_rejects_float_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.5)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("plan", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("plan", True)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("plan", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("plan", "40")
        result = ledger.settle("plan", "12.34")
        self.assertEqual(result, snap("100.00", "0.00", "12.34", "27.66", "87.66"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("27.66"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("plan", "20")
        ledger.settle("plan", "20")
        self.assertEqual(ledger.snapshot(), snap("50.00", "0.00", "20.00", "0.00", "30.00"))

    def test_zero_settlement_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("plan", "20")
        ledger.settle("plan", "0")
        self.assertEqual(ledger.snapshot(), snap("50.00", "0.00", "0.00", "20.00", "50.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("plan", "20")
        ledger.release("plan")
        self.assertEqual(ledger.snapshot(), snap("50.00", "0.00", "0.00", "20.00", "50.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("plan", "10")
        ledger.settle("plan", "4")
        ledger.reserve("build", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("plan", "7.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("build", "2.51")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.50", "0.00", "0.00", "2.50"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("plan", "7.50")
        ledger.reserve("build", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("plan", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("plan", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("plan", "-0.01")
        ledger.reserve("plan", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("plan", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("plan", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("plan", "1")

    def test_reserving_closed_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("plan", "1")
        ledger.settle("plan", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("plan", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("plan", "1")
        with self.assertRaises(LedgerError):
            ledger.release("plan")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("plan", "2")
        ledger.settle("plan", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("plan", "1")
        ledger.reserve("build", "2")
        ledger.release("build")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "1")
        with self.assertRaises(LedgerError):
            ledger.release("build")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("plan", "5")
        ledger.reserve("build", "8")
        ledger.settle("plan", "3.25")
        ledger.release("build")
        log = [entry.to_dict() for entry in ledger.audit_log]
        self.assertEqual(
            [(e["sequence"], e["action"], e["step_id"], e["amount"], e["released"]) for e in log],
            [
                (1, "reserve", "plan", "5.00", "0.00"),
                (2, "reserve", "build", "8.00", "0.00"),
                (3, "settle", "plan", "3.25", "1.75"),
                (4, "release", "build", "0.00", "8.00"),
            ],
        )
        self.assertEqual(
            log[-1]["snapshot"],
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.25",
                "released": "9.75",
                "available": "16.75",
            },
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("a", "3.333")
            ledger.settle("a", "1.111")
            return [entry.to_dict() for entry in ledger.audit_log]

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("plan", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
