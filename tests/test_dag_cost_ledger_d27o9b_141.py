import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_141 import CostLedger, LedgerError


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        ledger = CostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(ledger.snapshot()["reserved"], "1.01")

    def test_partial_refund(self) -> None:
        ledger = CostLedger(Decimal("10.00"))
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.settle("a", "2.50"), Decimal("1.50"))
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        self.assertEqual([e["action"] for e in ledger.audit_log], ["reserve", "settle", "release"])
        self.assertEqual([e["seq"] for e in ledger.audit_log], ["1", "2", "3"])

    def test_over_budget(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot()["available"], "0.00")

    def test_invalid_transitions(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(LedgerError):
            ledger.settle("x", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_negative_and_bad_types(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")

    def test_release(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.release("a"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot()["available"], "5.00")


if __name__ == "__main__":
    unittest.main()
