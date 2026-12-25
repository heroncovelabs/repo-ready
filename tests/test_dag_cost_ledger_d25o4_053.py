import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_053 import (
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    UnknownStepError,
    to_cents,
)

D = Decimal


class TestLedger(unittest.TestCase):
    def test_cent_rounding(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents(2), D("2.00"))

    def test_rejects_bad_amounts(self) -> None:
        ledger = CostLedger("10")
        for bad in ("-1", 0.1, "abc", "NaN"):
            with self.assertRaises(InvalidAmountError):
                ledger.reserve("s", bad)

    def test_partial_refund_on_settle(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.settle("a", "2.505"), D("1.49"))
        snap = ledger.snapshot()
        self.assertEqual(
            (snap.cap, snap.reserved, snap.settled, snap.available),
            (D("10.00"), D("0.00"), D("2.51"), D("7.49")),
        )

    def test_over_budget_refusal(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "3.01")

    def test_invalid_transitions(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("x", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_and_audit_order(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        ledger.reserve("b", "1.00")
        log = ledger.audit_log()
        self.assertEqual([e["action"] for e in log], ["reserve", "release", "reserve"])
        self.assertEqual([e["seq"] for e in log], [1, 2, 3])
        self.assertEqual(ledger.snapshot().as_dict()["reserved"], "1.00")


if __name__ == "__main__":
    unittest.main()
