import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_092 import (
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
)


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.01"))
        ledger.settle("a", Decimal("0.004"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "2.50")
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )
        self.assertEqual(ledger.released_total(), Decimal("1.50"))

    def test_over_budget(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "3.01")

    def test_invalid_inputs_and_transitions(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(InvalidAmountError):
            CostLedger("NaN")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("x", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_audit_log_order(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "3")
        ledger.settle("a", "1")
        ledger.release("b")
        log = [(e.seq, e.action, e.step) for e in ledger.audit_log()]
        self.assertEqual(
            log,
            [(1, "reserve", "a"), (2, "reserve", "b"), (3, "settle", "a"), (4, "release", "b")],
        )
        self.assertEqual(ledger.audit_log()[2].as_dict()["released"], "1.00")


if __name__ == "__main__":
    unittest.main()
