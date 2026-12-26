import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_141 import CostLedger, LedgerError


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        led = CostLedger("10")
        snap = led.reserve("a", "1.005")
        self.assertEqual(snap.reserved, Decimal("1.01"))
        self.assertEqual(snap.available, Decimal("8.99"))
        self.assertEqual(snap.as_dict()["cap"], "10.00")

    def test_partial_refund_on_settle(self) -> None:
        led = CostLedger(Decimal("10.00"))
        led.reserve("a", "4.00")
        snap = led.settle("a", "2.50")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("7.50"))
        self.assertEqual(led.released_total, Decimal("1.50"))

    def test_over_budget_refused(self) -> None:
        led = CostLedger("5")
        led.reserve("a", "3")
        with self.assertRaises(LedgerError):
            led.reserve("b", "2.01")
        led.reserve("b", "2.00")
        self.assertEqual(led.snapshot().available, Decimal("0.00"))

    def test_invalid_inputs_and_transitions(self) -> None:
        led = CostLedger("5")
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
        with self.assertRaises(LedgerError):
            CostLedger("-1")

    def test_audit_log_order(self) -> None:
        led = CostLedger("10")
        led.reserve("a", "2")
        led.reserve("b", "3")
        led.settle("a", "1")
        led.release("b")
        log = led.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual(log[2].released, Decimal("1.00"))
        self.assertEqual(led.snapshot().available, Decimal("9.00"))


if __name__ == "__main__":
    unittest.main()
