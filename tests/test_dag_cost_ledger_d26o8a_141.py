import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_141 import CostLedger, LedgerError


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        led = CostLedger("10")
        self.assertEqual(led.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(led.reserve("b", "0.124"), Decimal("0.12"))
        self.assertEqual(led.snapshot()["available"], "9.75")

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.settle("a", "2.50"), Decimal("1.50"))
        self.assertEqual(
            led.snapshot(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.50",
                "available": "7.50",
                "released": "1.50",
            },
        )
        self.assertEqual(
            [e["action"] for e in led.audit_log()], ["reserve", "settle", "release"]
        )
        self.assertEqual([e["seq"] for e in led.audit_log()], ["1", "2", "3"])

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
            led.reserve("c", "-1")
        with self.assertRaises(LedgerError):
            led.settle("a", "-1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1.01")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.release("a")

    def test_rejects_floats_and_negative_cap(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger(1.5)  # type: ignore[arg-type]
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        with self.assertRaises(LedgerError):
            CostLedger("NaN")

    def test_release_hold(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "2")
        self.assertEqual(led.release("a"), Decimal("2.00"))
        self.assertEqual(led.snapshot()["available"], "5.00")


if __name__ == "__main__":
    unittest.main()
