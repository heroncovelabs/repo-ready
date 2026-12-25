import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_080 import (
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    to_cents,
)


class TestCostLedger(unittest.TestCase):
    def test_cent_rounding_half_up(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("1.015")), Decimal("1.02"))
        with self.assertRaises(InvalidAmountError):
            to_cents(0.1)

    def test_partial_refund_on_settle(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))
        refund = ledger.settle("a", "2.505")
        self.assertEqual(refund, Decimal("1.49"))
        snap = ledger.snapshot()
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.51", "available": "7.49"},
        )
        self.assertEqual(ledger.released, Decimal("1.49"))

    def test_over_budget_refused(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "3.01")
        self.assertEqual(len(ledger.audit_log), 2)

    def test_overrun_within_available(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "2.00")
        self.assertEqual(ledger.settle("a", "3.00"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_invalid_amounts_and_transitions(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "abc")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.01")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_and_reconcile(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        ledger.settle("b", "1.50")
        rec = ledger.reconcile()
        self.assertEqual(rec["released"], "3.50")
        self.assertEqual(rec["settled"], "1.50")
        self.assertEqual(rec["available"], "8.50")
        self.assertEqual(rec["open_steps"], "")

    def test_audit_log_ordered_and_deterministic(self) -> None:
        def run() -> list:
            ledger = CostLedger("10.00")
            ledger.reserve("a", "4.00")
            ledger.reserve("b", "1.00")
            ledger.settle("a", "1.00")
            ledger.release("b")
            return ledger.audit_log

        log = run()
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual([e["action"] for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual(log, run())
        self.assertEqual(log[2]["released"], "3.00")
        self.assertEqual(log[-1]["balance"]["available"], "9.00")


if __name__ == "__main__":
    unittest.main()
