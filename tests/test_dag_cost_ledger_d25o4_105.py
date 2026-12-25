import unittest
from decimal import Decimal as D

from repo_ready.dag_cost_ledger_d25o4_105 import CostLedger, LedgerError


class TestLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        led = CostLedger("10")
        s = led.reserve("a", D("1.005"))
        self.assertEqual(s.reserved, D("1.01"))
        s = led.settle("a", "1.004")
        self.assertEqual(s.settled, D("1.00"))

    def test_partial_refund(self) -> None:
        led = CostLedger(D("10.00"))
        led.reserve("a", D("4.00"))
        s = led.settle("a", D("2.50"))
        self.assertEqual(s.to_dict(), {"cap": "10.00", "reserved": "0.00",
                                       "settled": "2.50", "available": "7.50"})
        self.assertEqual(led.audit_log()[-1]["released"], "1.50")

    def test_over_budget(self) -> None:
        led = CostLedger(D("5"))
        led.reserve("a", D("3"))
        with self.assertRaises(LedgerError):
            led.reserve("b", D("2.01"))
        led.reserve("b", D("2.00"))
        self.assertEqual(led.snapshot().available, D("0.00"))

    def test_invalid(self) -> None:
        led = CostLedger(D("5"))
        for bad in (D("-1"), 1.5, True, "x", D("NaN")):
            with self.assertRaises(LedgerError):
                led.reserve("a", bad)
        with self.assertRaises(LedgerError):
            CostLedger(-1)
        with self.assertRaises(LedgerError):
            led.settle("a", D("1"))
        led.reserve("a", D("2"))
        with self.assertRaises(LedgerError):
            led.reserve("a", D("1"))
        with self.assertRaises(LedgerError):
            led.settle("a", D("-1"))
        with self.assertRaises(LedgerError):
            led.settle("a", D("2.01"))
        led.settle("a", D("2"))
        with self.assertRaises(LedgerError):
            led.settle("a", D("1"))
        with self.assertRaises(LedgerError):
            led.reserve("a", D("1"))

    def test_release_and_log_order(self) -> None:
        led = CostLedger(D("5"))
        led.reserve("a", D("2"))
        led.release("a")
        with self.assertRaises(LedgerError):
            led.release("a")
        self.assertEqual(led.snapshot().available, D("5.00"))
        self.assertEqual([e["action"] for e in led.audit_log()], ["reserve", "release"])
        self.assertEqual([e["seq"] for e in led.audit_log()], [1, 2])


if __name__ == "__main__":
    unittest.main()
