import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_m23_c11 import (
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
)


def balances(ledger: WorkflowCostLedger) -> tuple[str, ...]:
    return tuple(ledger.snapshot().to_dict().values())  # cap, reserved, settled, released, available


class TestRounding(unittest.TestCase):
    def test_exact_cents_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, Decimal("0.10"))
        self.assertEqual(balances(ledger), ("0.30", "0.00", "0.30", "0.00", "0.00"))

    def test_charges_round_half_up(self) -> None:
        ledger = WorkflowCostLedger(10)
        self.assertEqual(ledger.reserve("a", "1.005").amount, Decimal("1.01"))
        self.assertEqual(ledger.settle("a", "0.004").amount, Decimal("0.00"))

    def test_cap_rounds_down(self) -> None:
        ledger = WorkflowCostLedger("1.009")
        self.assertEqual(ledger.snapshot().cap, Decimal("1.00"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "1.01")

    def test_caller_decimal_context_is_ignored(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = WorkflowCostLedger("100000.00")
            ledger.reserve("a", "12345.67")
            ledger.settle("a", "12345.66")
        self.assertEqual(balances(ledger), ("100000.00", "0.00", "12345.66", "0.01", "87654.34"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        entry = ledger.settle("a", "2.50")
        self.assertEqual(entry.released, Decimal("3.50"))
        self.assertEqual(balances(ledger), ("10.00", "0.00", "2.50", "3.50", "7.50"))

    def test_release_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        self.assertEqual(ledger.release("a").released, Decimal("6.00"))
        self.assertEqual(balances(ledger), ("10.00", "0.00", "0.00", "6.00", "10.00"))

    def test_overrun_within_available_is_charged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.settle("a", "6").released, Decimal("0.00"))
        self.assertEqual(balances(ledger), ("10.00", "4.00", "6.00", "0.00", "0.00"))


class TestRefusals(unittest.TestCase):
    def assert_refused(self, ledger, error, operation, *args) -> None:
        before = (ledger.snapshot(), ledger.audit_log())
        with self.assertRaises(error):
            operation(*args)
        self.assertEqual((ledger.snapshot(), ledger.audit_log()), before)

    def test_over_budget(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "b", "2.01")
        self.assert_refused(ledger, OverBudgetError, ledger.settle, "a", "5.01")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_invalid_amounts(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("held", "1")
        for bad in ("-0.001", -1, 0.1, True, None, "NaN", "Infinity", "abc", "1e999999"):
            with self.subTest(bad=bad):
                self.assert_refused(ledger, InvalidAmountError, ledger.reserve, "a", bad)
                self.assert_refused(ledger, InvalidAmountError, ledger.settle, "held", bad)
                with self.assertRaises(InvalidAmountError):
                    WorkflowCostLedger(bad)

    def test_negative_zero_is_plain_zero(self) -> None:
        self.assertEqual(str(WorkflowCostLedger("-0").snapshot().cap), "0.00")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("5")
        self.assert_refused(ledger, InvalidTransitionError, ledger.settle, "a", "1")
        self.assert_refused(ledger, InvalidTransitionError, ledger.release, "a")
        self.assert_refused(ledger, InvalidTransitionError, ledger.reserve, " ", "1")
        ledger.reserve("a", "1")
        self.assert_refused(ledger, InvalidTransitionError, ledger.reserve, "a", "1")
        ledger.settle("a", "1")
        self.assert_refused(ledger, InvalidTransitionError, ledger.reserve, "a", "1")
        self.assert_refused(ledger, InvalidTransitionError, ledger.settle, "a", "1")
        self.assert_refused(ledger, InvalidTransitionError, ledger.release, "a")


class TestAuditAndReconciliation(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "4")
        ledger.reserve("a", "3")
        ledger.settle("b", "1.25")
        return ledger

    def test_log_is_ordered_and_deterministic(self) -> None:
        log = self.run_workflow().audit_log()
        self.assertEqual(
            [(e.sequence, e.action, e.step_id) for e in log],
            [(1, "reserve", "b"), (2, "reserve", "a"), (3, "settle", "b")],
        )
        self.assertEqual(log[0].balance.available, Decimal("6.00"))
        self.assertEqual(
            [e.to_dict() for e in log],
            [e.to_dict() for e in self.run_workflow().audit_log()],
        )

    def test_reconcile_open_then_complete(self) -> None:
        ledger = self.run_workflow()
        report = ledger.reconcile()
        self.assertTrue(report.balanced)
        self.assertFalse(report.complete)
        self.assertEqual(report.open_steps, ("a",))
        self.assertEqual([s.step_id for s in report.steps], ["a", "b"])
        ledger.release("a")
        self.assertTrue(ledger.reconcile().complete)

    def test_reconcile_detects_drift(self) -> None:
        ledger = self.run_workflow()
        ledger._settled += Decimal("0.01")
        self.assertFalse(ledger.reconcile().balanced)


if __name__ == "__main__":
    unittest.main()
