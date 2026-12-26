import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_153 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        entry = ledger.reserve("fetch", "0.125")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        self.assertEqual(entry.amount, Decimal("0.13"))
        self.assertEqual(ledger.available, Decimal("9.88"))

    def test_repeated_tenths_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "27.35")
        self.assertEqual(entry.released, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "20.00")
        self.assertEqual(ledger.available, Decimal("0.00"))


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
        for bad in ("abc", "NaN", "Infinity", "1e30"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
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


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("a", "5")
            ledger.reserve("b", "7.50")
            ledger.settle("b", "7.25")
            ledger.settle("a", "5")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "b"), ("settle", "a")],
        )
        self.assertEqual(log[2].released, Decimal("0.25"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "12.25",
                "released": "0.25",
                "available": "7.75",
            },
        )


if __name__ == "__main__":
    unittest.main()
