import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_m23_b11 import (
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class LedgerTestCase(unittest.TestCase):
    def assert_balance(
        self, ledger: WorkflowCostLedger, reserved: str, settled: str, available: str
    ) -> None:
        balance = ledger.snapshot()
        self.assertEqual(
            (str(balance.reserved), str(balance.settled), str(balance.available)),
            (reserved, settled, available),
        )


class TestAmounts(LedgerTestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(str(ledger.snapshot().cap), "10.01")
        self.assertEqual(str(ledger.reserve("a", "1.005").amount), "1.01")
        self.assertEqual(str(ledger.reserve("b", "1.004").amount), "1.00")
        self.assert_balance(ledger, "2.01", "0.00", "8.00")

    def test_repeated_cents_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        self.assert_balance(ledger, "0.00", "0.30", "0.00")

    def test_caller_decimal_context_does_not_affect_results(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = WorkflowCostLedger("100000.00")
            ledger.reserve("a", "12345.67")
            ledger.settle("a", "12345.66")
            self.assert_balance(ledger, "0.00", "12345.66", "87654.34")
            self.assertTrue(ledger.reconcile().balanced)

    def test_rejects_bad_amounts_without_changing_state(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        log = ledger.audit_log
        for bad in ("-1", "-0.001", "NaN", "Infinity", "abc", "1E+100"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ledger.reserve("b", bad)
                with self.assertRaises(ValueError):
                    ledger.settle("a", bad)
                with self.assertRaises(ValueError):
                    WorkflowCostLedger(bad)
        for bad in (1.0, True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ledger.reserve("b", bad)
        self.assertEqual(ledger.audit_log, log)
        self.assert_balance(ledger, "1.00", "0.00", "4.00")

    def test_negative_zero_is_normalized(self) -> None:
        self.assertEqual(str(WorkflowCostLedger("-0").snapshot().cap), "0.00")

    def test_rejects_bad_step_ids(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")
        with self.assertRaises(TypeError):
            ledger.reserve(1, "1")


class TestBudget(LedgerTestCase):
    def test_refuses_reservation_over_available(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "5")
        ledger.reserve("b", "4")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("c", "1.01")
        self.assert_balance(ledger, "4.00", "5.00", "1.00")
        ledger.reserve("c", "1.00")
        self.assert_balance(ledger, "5.00", "5.00", "0.00")

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        entry = ledger.settle("a", "2.25")
        self.assertEqual(entry.released, D("5.25"))
        self.assertEqual(entry.overrun, D("0"))
        self.assertEqual(entry.balance.released, D("5.25"))
        self.assert_balance(ledger, "0.00", "2.25", "7.75")

    def test_overrun_within_available_is_charged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "4")
        entry = ledger.settle("a", "6")
        self.assertEqual((entry.released, entry.overrun), (D("0"), D("2")))
        self.assert_balance(ledger, "4.00", "6.00", "0.00")

    def test_overrun_beyond_available_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "4")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "6.01")
        self.assert_balance(ledger, "8.00", "0.00", "2.00")
        self.assertEqual(len(ledger.audit_log), 2)
        ledger.settle("a", "4")


class TestTransitions(LedgerTestCase):
    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        entry = ledger.release("a")
        self.assertEqual((entry.action, entry.released), ("release", D("3")))
        self.assert_balance(ledger, "0.00", "0.00", "10.00")

    def test_unreserved_step_cannot_settle_or_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertEqual(ledger.audit_log, ())

    def test_step_cannot_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("open", "1")
        ledger.reserve("settled", "1")
        ledger.settle("settled", "1")
        ledger.reserve("released", "1")
        ledger.release("released")
        for step in ("open", "settled", "released"):
            with self.subTest(step=step), self.assertRaises(InvalidTransitionError):
                ledger.reserve(step, "1")
        for step in ("settled", "released"):
            with self.subTest(step=step):
                with self.assertRaises(InvalidTransitionError):
                    ledger.settle(step, "1")
                with self.assertRaises(InvalidTransitionError):
                    ledger.release(step)
        self.assertEqual(len(ledger.audit_log), 5)


class TestAuditAndReconciliation(LedgerTestCase):
    @staticmethod
    def build() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("z", "5")
        ledger.reserve("b", "3")
        ledger.reserve("a", "2")
        ledger.settle("z", "6")
        ledger.release("b")
        return ledger

    def test_audit_log_is_ordered_with_balances(self) -> None:
        log = self.build().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "z"), ("reserve", "b"), ("reserve", "a"),
             ("settle", "z"), ("release", "b")],
        )
        self.assertEqual(log[0].balance.available, D("15"))
        self.assertEqual(log[-1].balance.available, D("12"))

    def test_reconcile_totals(self) -> None:
        ledger = self.build()
        ledger.reserve("c", "1")
        result = ledger.reconcile()
        self.assertTrue(result.balanced)
        self.assertEqual(result.total_held, D("11"))
        self.assertEqual(result.total_overrun, D("1"))
        self.assertEqual(result.open_steps, ("a", "c"))
        self.assertEqual(result.balance, ledger.snapshot())

    def test_output_is_deterministic_and_json_serializable(self) -> None:
        def render() -> str:
            ledger = self.build()
            return json.dumps(
                [ledger.reconcile().to_dict(), [e.to_dict() for e in ledger.audit_log]]
            )

        self.assertEqual(render(), render())
        self.assertEqual(
            self.build().snapshot().to_dict(),
            {"cap": "20.00", "reserved": "2.00", "settled": "6.00",
             "released": "3.00", "available": "12.00"},
        )


if __name__ == "__main__":
    unittest.main()
