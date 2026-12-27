import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_165 import DagCostLedger, LedgerError


class TestLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        led = DagCostLedger("10")
        led.reserve("a", "1.005")
        self.assertEqual(led.snapshot()["reserved"], "1.01")

    def test_partial_refund(self) -> None:
        led = DagCostLedger(Decimal("10"))
        led.reserve("a", "4.00")
        self.assertEqual(led.settle("a", "2.50"), Decimal("1.50"))
        self.assertEqual(
            led.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        self.assertEqual(
            [e["action"] for e in led.audit_log], ["reserve", "settle", "release"]
        )

    def test_over_budget(self) -> None:
        led = DagCostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(LedgerError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.snapshot()["available"], "0.00")

    def test_invalid(self) -> None:
        led = DagCostLedger("5")
        with self.assertRaises(LedgerError):
            led.reserve("a", "-0.004")
        with self.assertRaises(LedgerError):
            led.reserve("a", 1.5)
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("zzz", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1.01")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            DagCostLedger("-1")

    def test_release(self) -> None:
        led = DagCostLedger("5")
        led.reserve("a", "2")
        led.release("a")
        self.assertEqual(led.snapshot()["available"], "5.00")


if __name__ == "__main__":
    unittest.main()
