import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_035 import (
    CostLedger,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    to_cents,
)

D = Decimal


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents(3), D("3.00"))
        with self.assertRaises(TypeError):
            to_cents(0.1)

    def test_reserve_and_snapshot(self) -> None:
        led = CostLedger("10")
        snap = led.reserve("a", "2.505")
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "2.51", "settled": "0.00", "available": "7.49"},
        )

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "4.00")
        snap = led.settle("a", "1.25")
        self.assertEqual(
            (snap.reserved, snap.settled, snap.available),
            (D("0.00"), D("1.25"), D("8.75")),
        )
        self.assertEqual(led.audit_log()[-1].released, D("2.75"))

    def test_over_budget_refusal(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(OverBudgetError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.available, D("0.00"))
        with self.assertRaises(OverBudgetError):
            led.settle("a", "3.01")
        self.assertEqual(len(led.audit_log()), 2)

    def test_overrun_within_available(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        snap = led.settle("a", "2.50")
        self.assertEqual(snap.available, D("2.50"))

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(InvalidTransitionError):
            led.settle("x", "1")
        led.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.release("a")

    def test_negative_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        led = CostLedger("5")
        with self.assertRaises(LedgerError):
            led.reserve("a", "-0.01")
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "-1")

    def test_release_and_audit_order(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        led.reserve("b", "1")
        led.release("a")
        led.settle("b", "1")
        log = led.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [e.action for e in log], ["reserve", "reserve", "release", "settle"]
        )
        self.assertEqual(log[2].released, D("2.00"))
        self.assertEqual(led.snapshot().available, D("4.00"))

    def test_exact_decimal_sum(self) -> None:
        led = CostLedger("1")
        for i in range(10):
            led.reserve(f"s{i}", "0.10")
        self.assertEqual(led.available, D("0.00"))


if __name__ == "__main__":
    unittest.main()
