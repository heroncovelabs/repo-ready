import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_192 import (
    CostLedger,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    to_cents,
)


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(1), Decimal("1.00"))
        led = CostLedger("10")
        led.reserve("a", "0.1")
        led.reserve("b", "0.2")
        self.assertEqual(led.reserved, Decimal("0.30"))

    def test_partial_refund(self) -> None:
        led = CostLedger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.snapshot()["available"], "6.00")
        refund = led.settle("a", "1.25")
        self.assertEqual(refund, Decimal("2.75"))
        self.assertEqual(
            led.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "1.25", "available": "8.75"},
        )

    def test_over_budget(self) -> None:
        led = CostLedger("5.00")
        led.reserve("a", "3.00")
        with self.assertRaises(OverBudgetError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.available, Decimal("0.00"))
        with self.assertRaises(OverBudgetError):
            led.settle("a", "3.01")
        self.assertEqual(led.reserved, Decimal("5.00"))

    def test_overrun_within_available(self) -> None:
        led = CostLedger("5.00")
        led.reserve("a", "2.00")
        self.assertEqual(led.settle("a", "3.00"), Decimal("0.00"))
        self.assertEqual(led.available, Decimal("2.00"))

    def test_invalid_amounts(self) -> None:
        led = CostLedger("5.00")
        for bad in ("-1", Decimal("NaN"), 1.5, "abc", True):
            with self.assertRaises(InvalidAmountError):
                led.reserve("a", bad)
        with self.assertRaises(InvalidAmountError):
            CostLedger("-1")

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5.00")
        with self.assertRaises(InvalidTransitionError):
            led.settle("x", "1")
        with self.assertRaises(InvalidTransitionError):
            led.release("x")
        led.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")
        led.reserve("b", "1")
        self.assertEqual(led.release("b"), Decimal("1.00"))
        with self.assertRaises(InvalidTransitionError):
            led.settle("b", "1")

    def test_audit_log_order(self) -> None:
        led = CostLedger("5.00")
        led.reserve("a", "2")
        led.reserve("b", "1")
        led.settle("a", "1.5")
        led.release("b")
        log = led.audit_log()
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e["action"], e["step_id"]) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(led.audit_log(), log)


if __name__ == "__main__":
    unittest.main()
