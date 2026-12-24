import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_a11 import CostLedger, LedgerError


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding_half_up(self) -> None:
        led = CostLedger("10")
        self.assertEqual(led.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(led.reserve("b", Decimal("1.004")), Decimal("1.00"))
        self.assertEqual(led.snapshot().reserved, Decimal("2.01"))

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.settle("a", "2.50"), Decimal("1.50"))
        snap = led.snapshot().as_dict()
        self.assertEqual(
            snap,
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
        with self.assertRaises(LedgerError):
            led.settle("a", "3.01")

    def test_overrun_within_available(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        self.assertEqual(led.settle("a", "4"), Decimal("0.00"))
        self.assertEqual(led.available, Decimal("1.00"))

    def test_invalid_inputs_and_transitions(self) -> None:
        led = CostLedger("5")
        for bad in ("-1", 1.5, "abc", "NaN", None, True):
            with self.assertRaises(LedgerError):
                led.reserve("x", bad)
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        with self.assertRaises(LedgerError):
            led.reserve("", "1")
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("zzz", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "-1")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.release("a")

    def test_release_and_audit_order(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "2")
        led.reserve("b", "3")
        self.assertEqual(led.release("a"), Decimal("2.00"))
        led.settle("b", "1")
        log = led.audit_log()
        self.assertEqual([e["seq"] for e in log], ["1", "2", "3", "4"])
        self.assertEqual([e["action"] for e in log], ["reserve", "reserve", "release", "settle"])
        self.assertEqual(log[3]["released"], "2.00")
        self.assertEqual(led.audit_log(), log)
        with self.assertRaises(LedgerError):
            led.settle("a", "1")


if __name__ == "__main__":
    unittest.main()
