import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_b11 import (
    CostLedger,
    InsufficientBudgetError,
    InvalidTransitionError,
    LedgerError,
    to_cents,
)

D = Decimal


def _scenario() -> list:
    led = CostLedger("5")
    led.reserve("a", "2")
    led.reserve("b", "1")
    led.cancel("a")
    led.settle("b", "0.50")
    return led.audit_log()


class TestLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents(3), D("3.00"))
        with self.assertRaises(LedgerError):
            to_cents(0.1)

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "4.00")
        self.assertEqual(
            led.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "4.00", "settled": "0.00", "available": "6.00"},
        )
        self.assertEqual(led.settle("a", "2.505"), D("1.49"))
        snap = led.snapshot()
        self.assertEqual(
            (snap.reserved, snap.settled, snap.available),
            (D("0.00"), D("2.51"), D("7.49")),
        )
        self.assertEqual(led.released, D("1.49"))

    def test_over_budget_refusal(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(InsufficientBudgetError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.available, D("0.00"))
        with self.assertRaises(InsufficientBudgetError):
            led.settle("a", "3.01")
        self.assertEqual(led.reserved, D("5.00"))

    def test_overage_within_available(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        self.assertEqual(led.settle("a", "4"), D("0.00"))
        self.assertEqual(led.available, D("1.00"))

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(InvalidTransitionError):
            led.settle("x", "1")
        with self.assertRaises(InvalidTransitionError):
            led.cancel("x")
        led.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")

    def test_negative_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        led = CostLedger("5")
        with self.assertRaises(LedgerError):
            led.reserve("a", "-0.01")
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "-1")

    def test_cancel_and_audit_log_order(self) -> None:
        log = _scenario()
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [e["action"] for e in log], ["reserve", "reserve", "cancel", "settle"]
        )
        self.assertEqual(log[2]["released"], "2.00")
        self.assertEqual(log[-1]["released"], "0.50")
        self.assertEqual(log[-1]["available"], "4.50")
        self.assertEqual(log, _scenario())


if __name__ == "__main__":
    unittest.main()
