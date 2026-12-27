import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_079 import (
    BalanceSnapshot,
    LedgerError,
    StepStatus,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.cap_usd, Decimal("10.01"))
        ledger.reserve("fetch", Decimal("0.125"))
        ledger.reserve("parse", "0.124")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.25"))
        self.assertEqual(snap.available_usd, Decimal("9.76"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger(1)
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled_usd, Decimal("1.00"))
        self.assertEqual(snap.available_usd, Decimal("0.00"))

    def test_float_amounts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap_usd=Decimal("100.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("27.35"),
                available_usd=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.released_usd, Decimal("12.65"))
        self.assertEqual(ledger.audit_log[-1].released_usd, Decimal("12.65"))
        self.assertEqual(ledger.step_status("build"), StepStatus.SETTLED)

    def test_settle_exact_and_zero(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.reserve("b", "3")
        ledger.settle("a", "2")
        ledger.settle("b", "0")
        self.assertEqual(ledger.settled_usd, Decimal("2.00"))
        self.assertEqual(ledger.released_usd, Decimal("3.00"))
        self.assertEqual(ledger.available_usd, Decimal("3.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        snap = ledger.release("a")
        self.assertEqual(snap.available_usd, Decimal("10.00"))
        self.assertEqual(ledger.released_usd, Decimal("4.50"))
        self.assertEqual(ledger.step_status("a"), StepStatus.RELEASED)


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.available_usd, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_settlement_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.step_status("a"), StepStatus.RESERVED)

    def test_released_budget_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("50")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", Decimal("-1"))

    def test_invalid_decimal_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "NaN")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            log[2].balance.as_dict(),
            {
                "cap_usd": "20.00",
                "reserved_usd": "5.00",
                "settled_usd": "6.50",
                "available_usd": "8.50",
            },
        )
        self.assertEqual(log[3].balance.available_usd, Decimal("13.50"))

    def test_identical_operations_give_identical_logs(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.111")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
