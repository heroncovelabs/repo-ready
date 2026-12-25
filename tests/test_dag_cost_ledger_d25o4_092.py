import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_092 import (
    AuditEntry,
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
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.124"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.25", "0.00", "0.00", "9.76"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger(1)
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
            ledger.settle(f"s{index}", "0.10")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00", "0.00"))

    def test_all_balances_are_decimal(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 2)
        for value in vars(ledger.snapshot()).values():
            self.assertIsInstance(value, Decimal)

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_invalid_decimal_strings_are_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        for value in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", value)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "33.33")
        self.assertEqual(entry.amount, Decimal("33.33"))
        self.assertEqual(entry.released, Decimal("6.67"))
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "33.33", "6.67", "66.67"))

    def test_zero_charge_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        entry = ledger.settle("a", "0")
        self.assertEqual(entry.released, Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))

    def test_release_frees_hold_without_charge(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        entry = ledger.release("a")
        self.assertEqual(entry.amount, Decimal("0.00"))
        self.assertEqual(entry.released, Decimal("4.00"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "4.00", "10.00"))

    def test_refunded_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7.50")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "0.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaisesRegex(LedgerError, "exceeds its reservation"):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "3.00", "0.00", "0.00", "7.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "negative"):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "negative"):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.release("ghost")

    def test_closed_steps_cannot_be_settled_or_released(self) -> None:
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
        ledger.reserve("train", "30")
        ledger.settle("fetch", "8.25")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("10.00"), Decimal("0.00"),
                           snap("50.00", "10.00", "0.00", "0.00", "40.00")),
                AuditEntry(2, "reserve", "train", Decimal("30.00"), Decimal("0.00"),
                           snap("50.00", "40.00", "0.00", "0.00", "10.00")),
                AuditEntry(3, "settle", "fetch", Decimal("8.25"), Decimal("1.75"),
                           snap("50.00", "30.00", "8.25", "1.75", "11.75")),
                AuditEntry(4, "release", "train", Decimal("0.00"), Decimal("30.00"),
                           snap("50.00", "0.00", "8.25", "31.75", "41.75")),
            ),
        )

    def test_identical_workflows_produce_identical_logs(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_snapshot_as_dict_uses_cent_strings(self) -> None:
        self.assertEqual(
            self.run_workflow().snapshot().as_dict(),
            {
                "cap": "50.00",
                "reserved": "0.00",
                "settled": "8.25",
                "released": "31.75",
                "available": "41.75",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 4)


if __name__ == "__main__":
    unittest.main()
