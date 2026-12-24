import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_d11 import CostLedger, LedgerError


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding_exact(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "0.125")
        led.reserve("b", Decimal("0.124"))
        self.assertEqual(led.snapshot()["reserved"], "0.25")
        self.assertEqual(led.snapshot()["available"], "9.75")

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.settle("a", "2.50"), Decimal("1.50"))
        self.assertEqual(
            led.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        self.assertEqual(led.released, Decimal("1.50"))

    def test_over_budget_refused(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(LedgerError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.available, Decimal("0.00"))

    def test_invalid_transitions(self) -> None:
        led = CostLedger("5")
        with self.assertRaises(LedgerError):
            led.settle("x", "1")
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("n", "-1")
        with self.assertRaises(LedgerError):
            led.reserve("f", 1.5)
        with self.assertRaises(LedgerError):
            led.settle("a", "1.01")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            CostLedger("-1")

    def test_release_and_audit_order(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        led.reserve("b", "1")
        led.release("a")
        led.settle("b", "0.40")
        log = led.audit_log()
        self.assertEqual([e["action"] for e in log], ["reserve", "reserve", "release", "settle"])
        self.assertEqual([e["seq"] for e in log], ["1", "2", "3", "4"])
        self.assertEqual(led.snapshot()["available"], "4.60")
        with self.assertRaises(LedgerError):
            led.release("a")


if __name__ == "__main__":
    unittest.main()
