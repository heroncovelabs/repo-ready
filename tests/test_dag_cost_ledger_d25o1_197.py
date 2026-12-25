import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_197 import CostLedger, LedgerError, to_cents


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(2), Decimal("2.00"))
        with self.assertRaises(LedgerError):
            to_cents(0.1)

    def test_reserve_and_snapshot(self) -> None:
        led = CostLedger("10")
        snap = led.reserve("a", "3.333")
        self.assertEqual(snap.reserved, Decimal("3.33"))
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "3.33", "settled": "0.00", "available": "6.67"},
        )

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "4")
        snap = led.settle("a", "2.50")
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("7.50"))
        self.assertEqual(led.reconcile()["released"], "1.50")
        self.assertTrue(led.reconcile()["balanced"])

    def test_over_budget_refused(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "4")
        with self.assertRaises(LedgerError):
            led.reserve("b", "1.01")
        led.reserve("b", "1.00")
        self.assertEqual(led.snapshot().available, Decimal("0.00"))

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(LedgerError):
            led.settle("x", "1")
        led.reserve("a", "2")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "2.01")
        led.settle("a", "2")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.release("a")

    def test_negative_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        led = CostLedger("5")
        with self.assertRaises(LedgerError):
            led.reserve("a", "-1")
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "-0.01")

    def test_release_and_audit_order(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        led.reserve("b", "1")
        led.release("b")
        led.settle("a", "1.999")
        log = led.audit_log()
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual([e["action"] for e in log], ["reserve", "reserve", "release", "settle"])
        self.assertEqual(log[3]["amount"], "2.00")
        self.assertEqual(log[3]["released"], "0.00")
        self.assertEqual(led.reconcile()["open_steps"], [])


if __name__ == "__main__":
    unittest.main()
