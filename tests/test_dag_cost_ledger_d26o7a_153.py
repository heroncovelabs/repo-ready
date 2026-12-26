import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_153 import (
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    to_cents,
)

D = Decimal


class TestLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents(3), D("3.00"))
        self.assertEqual(to_cents("1.235"), D("1.24"))

    def test_rejects_bad_amounts(self) -> None:
        for bad in ("-1", D("-0.01"), 1.5, "abc", D("NaN"), True):
            with self.assertRaises(InvalidAmountError):
                to_cents(bad)

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "4.00")
        snap = led.settle("a", "2.505")
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.51", "available": "7.49"},
        )
        self.assertEqual(led.released, D("1.49"))
        self.assertTrue(led.reconcile()["balanced"])

    def test_over_budget_refused(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(OverBudgetError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.available, D("0.00"))
        with self.assertRaises(OverBudgetError):
            led.settle("a", "3.01")
        self.assertEqual(led.reserved, D("5.00"))

    def test_overrun_within_available(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        led.settle("a", "3.50")
        self.assertEqual(led.settled, D("3.50"))
        self.assertEqual(led.available, D("1.50"))

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(InvalidTransitionError):
            led.settle("x", "1")
        with self.assertRaises(InvalidTransitionError):
            led.release("x")
        led.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            led.reserve("a", "1")

    def test_release_and_audit_log(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        led.release("a")
        led.reserve("b", "1")
        led.settle("b", "0.50")
        log = led.audit_log()
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [e["action"] for e in log], ["reserve", "release", "reserve", "settle"]
        )
        self.assertEqual(log[-1]["released"], "0.50")
        self.assertEqual(led.released, D("2.50"))
        self.assertEqual(led.reconcile()["settled_steps"], ["b"])
        self.assertEqual(led.audit_log(), log)

    def test_failed_ops_not_logged(self) -> None:
        led = CostLedger("1")
        with self.assertRaises(OverBudgetError):
            led.reserve("a", "2")
        self.assertEqual(led.audit_log(), [])


if __name__ == "__main__":
    unittest.main()
