import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_180 import (
    CostLedger,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    to_money,
)


class CostLedgerTests(unittest.TestCase):
    def test_cent_rounding_half_up(self) -> None:
        self.assertEqual(to_money("1.005"), Decimal("1.01"))
        self.assertEqual(to_money("1.004"), Decimal("1.00"))
        self.assertEqual(to_money(2), Decimal("2.00"))

    def test_rejects_float_and_negative(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_money(1.5)
        with self.assertRaises(InvalidAmountError):
            to_money("-0.01")
        with self.assertRaises(InvalidAmountError):
            CostLedger("10").reserve("a", "-1")

    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.settle("a", "2.505"), Decimal("1.49"))
        snap = ledger.snapshot()
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.51", "available": "7.49"},
        )
        self.assertEqual(ledger.reconcile(), snap)

    def test_over_budget_refusal(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "3.01")

    def test_invalid_transitions(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("x", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reconcile()
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_release_and_audit_order(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.release("b"), Decimal("2.00"))
        ledger.settle("a", "1")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "release", "settle"])
        self.assertEqual(log[-1].released, Decimal("2.00"))
        self.assertEqual(log[1].snapshot.reserved, Decimal("5.00"))


if __name__ == "__main__":
    unittest.main()
