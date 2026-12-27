import unittest
from decimal import Decimal, Inexact, ROUND_DOWN, localcontext

from repo_ready.dag_cost_ledger_d27o9a_065 import (
    BalanceSnapshot,
    BudgetExceededError,
    WorkflowCostLedger,
)

def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available)
    )

class TestWorkflowCostLedger(unittest.TestCase):
    def test_cent_rounding_is_exact_and_independent_of_caller_context(self) -> None:
        with localcontext() as context:
            context.prec = 2
            context.rounding = ROUND_DOWN
            context.traps[Inexact] = True
            ledger = WorkflowCostLedger("999.995")
            ledger.reserve("build", Decimal("0.105"))
            ledger.reserve("test", "0.204")
            ledger.settle("build", "0.045")

        snapshot = ledger.snapshot()
        self.assertEqual(snapshot, balance("1000.00", "0.20", "0.05", "999.75"))
        for amount in (snapshot.cap, snapshot.reserved, snapshot.settled, snapshot.available):
            self.assertEqual(amount.as_tuple().exponent, -2)

    def test_partial_refund_and_ordered_audit(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        initial = ledger.snapshot()
        first = ledger.reserve("build", "6")
        second = ledger.reserve("test", "4")
        third = ledger.settle("build", "2.75")
        fourth = ledger.reserve("package", "3.25")
        fifth = ledger.settle("package", "0")
        sixth = ledger.settle("test", "4")

        self.assertEqual(initial, balance("10", "0", "0", "10"))
        self.assertEqual(first.balance, balance("10", "6", "0", "4"))
        self.assertEqual(second.balance, balance("10", "10", "0", "0"))
        self.assertEqual(third.reserved_usd, Decimal("6.00"))
        self.assertEqual(third.settled_usd, Decimal("2.75"))
        self.assertEqual(third.released_usd, Decimal("3.25"))
        self.assertEqual(third.balance, balance("10", "4", "2.75", "3.25"))
        self.assertEqual(fourth.balance, balance("10", "7.25", "2.75", "0"))
        self.assertEqual(fifth.released_usd, Decimal("3.25"))
        self.assertEqual(sixth.released_usd, Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "6.75", "3.25"))
        self.assertEqual(ledger.audit_log, (first, second, third, fourth, fifth, sixth))
        self.assertEqual([event.sequence for event in ledger.audit_log], list(range(1, 7)))
        self.assertEqual(
            [(event.action, event.step_id) for event in ledger.audit_log],
            [
                ("reserve", "build"),
                ("reserve", "test"),
                ("settle", "build"),
                ("reserve", "package"),
                ("settle", "package"),
                ("settle", "test"),
            ],
        )

    def test_over_budget_reservation_and_settlement_are_atomic(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "5")
        ledger.reserve("test", "4")
        original = ledger.snapshot(), ledger.audit_log

        with self.assertRaises(BudgetExceededError):
            ledger.reserve("package", "1.005")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("build", "6.01")
        self.assertEqual((ledger.snapshot(), ledger.audit_log), original)

        event = ledger.settle("build", "6")
        self.assertEqual(event.released_usd, Decimal("0.00"))
        self.assertEqual(event.balance, balance("10", "4", "6", "0"))
        ledger.settle("test", "4")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("package", "0.01")
        self.assertEqual(ledger.snapshot(), balance("10", "0", "10", "0"))

    def test_invalid_transitions_do_not_change_state(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("build", "0")
        before = ledger.snapshot(), ledger.audit_log

        with self.assertRaises(ValueError):
            ledger.reserve("build", "0")
        with self.assertRaises(ValueError):
            ledger.settle("missing", "0")
        with self.assertRaises(ValueError):
            ledger.settle("build", "-0.001")
        self.assertEqual((ledger.snapshot(), ledger.audit_log), before)

        ledger.settle("build", "0")
        after = ledger.snapshot(), ledger.audit_log
        with self.assertRaises(ValueError):
            ledger.settle("build", "0")
        with self.assertRaises(ValueError):
            ledger.reserve("build", "0")
        self.assertEqual((ledger.snapshot(), ledger.audit_log), after)

    def test_rejects_negative_nonfinite_and_inexact_input_types(self) -> None:
        ledger = WorkflowCostLedger("1")
        for amount in ("-0.001", "NaN", "sNaN", "Infinity", "not a number"):
            with self.subTest(amount=amount):
                with self.assertRaises(ValueError):
                    WorkflowCostLedger(amount)
                with self.assertRaises(ValueError):
                    ledger.reserve("build", amount)
        for amount in (0.1, True):
            with self.subTest(amount=amount):
                with self.assertRaises(TypeError):
                    ledger.reserve("build", amount)
        self.assertEqual(ledger.audit_log, ())
        self.assertEqual(ledger.snapshot(), balance("1", "0", "0", "1"))

if __name__ == "__main__":
    unittest.main()
