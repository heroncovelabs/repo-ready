import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_247 import (
    AuditEntry,
    BalanceSnapshot,
    BudgetExceededError,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(ledger.reserve("b", Decimal("0.124")), Decimal("0.12"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_repeated_tenths_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        released = ledger.settle("build", "33.33")
        self.assertEqual(released, Decimal("6.67"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("33.33"),
                released=Decimal("6.67"),
                available=Decimal("66.67"),
            ),
        )

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        self.assertEqual(ledger.reserve("b", "6"), Decimal("6.00"))

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.51")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.50"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")
        self.assertEqual(ledger.reserve("b", "2"), Decimal("2.00"))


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

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "0")

    def test_double_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))


class TestAuditAndSnapshot(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("build", "20")
        ledger.settle("build", "15.50")
        ledger.settle("fetch", "10")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("10.00"), Decimal("0.00")),
                AuditEntry(2, "reserve", "build", Decimal("20.00"), Decimal("0.00")),
                AuditEntry(3, "settle", "build", Decimal("15.50"), Decimal("4.50")),
                AuditEntry(4, "settle", "fetch", Decimal("10.00"), Decimal("0.00")),
            ),
        )
        self.assertEqual(
            ledger.audit_log[2].to_dict(),
            {"seq": 3, "action": "settle", "step_id": "build", "amount": "15.50", "released": "4.50"},
        )

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("a", "7.255")
            ledger.reserve("b", "3")
            ledger.settle("a", "5")
            return ledger.snapshot().to_dict()

        self.assertEqual(run(), run())
        self.assertEqual(
            run(),
            {
                "cap": "20.00",
                "reserved": "3.00",
                "settled": "5.00",
                "released": "2.26",
                "available": "12.00",
            },
        )


if __name__ == "__main__":
    unittest.main()
