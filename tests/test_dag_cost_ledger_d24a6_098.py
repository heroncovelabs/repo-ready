import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_098 import (
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    OverBudgetError,
    UnreservedStepError,
    to_money,
)


class TestLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_money("0.125"), Decimal("0.13"))
        self.assertEqual(to_money("0.124"), Decimal("0.12"))
        self.assertEqual(to_money(3), Decimal("3.00"))

    def test_rejects_bad_amounts(self) -> None:
        for bad in ("-1", 0.1, "abc", "NaN", "Infinity"):
            with self.assertRaises(InvalidAmountError):
                to_money(bad)

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10")
        snap = led.reserve("a", "4.00")
        self.assertEqual(snap.available, Decimal("6.00"))
        snap = led.settle("a", "2.50")
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        self.assertEqual(led.released, Decimal("1.50"))

    def test_over_budget_refusal(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(OverBudgetError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "1")
        with self.assertRaises(OverBudgetError):
            led.settle("a", "1.01")
        self.assertEqual(led.reserved, Decimal("1.00"))

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(UnreservedStepError):
            led.settle("x", "1")
        with self.assertRaises(UnreservedStepError):
            led.release("x")
        led.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1")
        with self.assertRaises(UnreservedStepError):
            led.settle("a", "1")
        with self.assertRaises(InvalidAmountError):
            led.reserve("b", "-1")

    def test_release_and_audit_log_order(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        led.reserve("b", "1")
        led.release("a")
        led.settle("b", "0.75")
        log = led.audit_log
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [e["action"] for e in log], ["reserve", "reserve", "release", "settle"]
        )
        self.assertEqual(log[-1]["released"], "0.25")
        self.assertEqual(log[-1]["balance"]["available"], "4.25")
        self.assertEqual(led.released, Decimal("2.25"))


if __name__ == "__main__":
    unittest.main()
