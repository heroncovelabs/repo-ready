import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_165 import (
    CostLedger,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    to_cents,
)


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.125"), Decimal("1.13"))

    def test_rejects_float_and_negative(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(0.1)
        with self.assertRaises(LedgerError):
            to_cents("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")

    def test_partial_refund_on_settle(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))
        self.assertEqual(ledger.settle("a", "2.505"), Decimal("1.49"))
        snap = ledger.snapshot().as_dict()
        self.assertEqual(
            snap,
            dict(cap="10.00", reserved="0.00", settled="2.51", available="7.49"),
        )
        self.assertEqual(ledger.released, Decimal("1.49"))

    def test_over_budget_refusal(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "1.01")

    def test_invalid_transitions(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("x", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_and_audit_order(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "2")
        ledger.reserve("b", "1")
        ledger.release("a")
        ledger.settle("b", "0.50")
        log = ledger.audit_log()
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [e["action"] for e in log], ["reserve", "reserve", "release", "settle"]
        )
        self.assertEqual(log[-1]["snapshot"]["available"], "4.50")
        self.assertEqual(ledger.released, Decimal("2.50"))


if __name__ == "__main__":
    unittest.main()
