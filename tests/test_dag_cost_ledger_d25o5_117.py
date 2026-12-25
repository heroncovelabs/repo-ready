import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_117 import CostLedger, LedgerError


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        led = CostLedger("10")
        self.assertEqual(led.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(led.reserve("b", "1.004"), Decimal("1.00"))
        self.assertEqual(led.snapshot()["available"], "7.99")

    def test_partial_refund(self) -> None:
        led = CostLedger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.settle("a", "2.50"), Decimal("1.50"))
        self.assertEqual(
            led.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        self.assertEqual(led.released, Decimal("1.50"))
        self.assertEqual([e["action"] for e in led.audit_log()], ["reserve", "settle"])
        self.assertEqual([e["seq"] for e in led.audit_log()], [1, 2])

    def test_over_budget(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(LedgerError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.available, Decimal("0.00"))
        self.assertEqual(len(led.audit_log()), 2)

    def test_invalid(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            led.reserve("a", 1.5)
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("zzz", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "-1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1.01")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")

    def test_release(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        self.assertEqual(led.release("a"), Decimal("2.00"))
        with self.assertRaises(LedgerError):
            led.release("a")
        self.assertEqual(led.available, Decimal("5.00"))


if __name__ == "__main__":
    unittest.main()
