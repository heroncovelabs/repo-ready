import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d25o4_165 import (
    BalanceSnapshot,
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
)


def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available)
    )


def run_workflow() -> WorkflowCostLedger:
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("plan", "4.00")
    ledger.reserve("build", "5.00")
    ledger.settle("plan", "2.50")
    ledger.release("build")
    return ledger


class LedgerTestCase(unittest.TestCase):
    def assert_refused(self, ledger, error, operation, *args) -> str:
        """Assert the operation raises and changes nothing; return the message."""
        before = (ledger.snapshot(), ledger.released, ledger.steps, ledger.audit_log)
        with self.assertRaises(error) as caught:
            operation(*args)
        after = (ledger.snapshot(), ledger.released, ledger.steps, ledger.audit_log)
        self.assertEqual(before, after)
        return str(caught.exception)


class TestAmounts(LedgerTestCase):
    def test_holds_and_charges_round_half_up_to_cents(self) -> None:
        cases = {"1.004": "1.00", "1.005": "1.01", "1.015": "1.02", "1.0049999": "1.00", "1": "1.00"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                ledger = WorkflowCostLedger("10")
                self.assertEqual(str(ledger.reserve("a", raw).hold), expected)
                ledger.reserve("b", "2")
                self.assertEqual(str(ledger.settle("b", raw).settled), expected)

    def test_cap_is_never_rounded_up(self) -> None:
        self.assertEqual(str(WorkflowCostLedger("10.009").workflow_cap_usd), "10.00")

    def test_cent_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot(), balance("0.30", "0.30", "0.00", "0.00"))
        self.assert_refused(ledger, BudgetExceededError, ledger.reserve, "c", "0.01")

    def test_independent_of_ambient_decimal_context(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = WorkflowCostLedger("12345.67")
            ledger.reserve("a", "1234.56")
            ledger.settle("a", "1000.01")
            self.assertEqual(
                ledger.snapshot(), balance("12345.67", "0.00", "1000.01", "11345.66")
            )
            self.assertEqual(ledger.released, Decimal("234.55"))
            self.assertTrue(ledger.reconcile().balanced)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaisesRegex(ValueError, "workflow_cap_usd must not be negative"):
            WorkflowCostLedger("-0.01")
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        for bad in ("-1", "-0.001", Decimal("-5"), -1):
            with self.subTest(bad=bad):
                self.assert_refused(ledger, ValueError, ledger.reserve, "b", bad)
                self.assert_refused(ledger, ValueError, ledger.settle, "a", bad)

    def test_rejects_malformed_amounts(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        for bad in ("abc", "NaN", "sNaN", "Infinity", "1e40"):
            with self.subTest(bad=bad):
                self.assert_refused(ledger, ValueError, ledger.reserve, "b", bad)
                self.assert_refused(ledger, ValueError, ledger.settle, "a", bad)

    def test_rejects_non_decimal_types(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        for bad in (1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    WorkflowCostLedger(bad)
                self.assert_refused(ledger, TypeError, ledger.reserve, "b", bad)
                self.assert_refused(ledger, TypeError, ledger.settle, "a", bad)

    def test_negative_zero_is_plain_zero(self) -> None:
        ledger = WorkflowCostLedger("1")
        self.assertEqual(str(ledger.reserve("a", "-0").hold), "0.00")


class TestSettlement(LedgerTestCase):
    def test_partial_refund_returns_remainder_to_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        record = ledger.settle("a", "3.335")
        self.assertEqual(
            record.to_dict(),
            {
                "step_id": "a",
                "status": "settled",
                "hold": "10.00",
                "settled": "3.34",
                "released": "6.66",
            },
        )
        self.assertEqual(ledger.released, Decimal("6.66"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "3.34", "6.66"))
        ledger.reserve("b", "6.66")
        self.assertEqual(ledger.snapshot(), balance("10", "6.66", "3.34", "0"))

    def test_full_and_zero_charges(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("full", "4")
        ledger.reserve("free", "5")
        self.assertEqual(ledger.settle("full", "4").released, Decimal("0"))
        self.assertEqual(ledger.settle("free", "0").released, Decimal("5"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "4", "6"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        record = ledger.release("a")
        self.assertEqual((record.status, record.released), ("released", Decimal("4")))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "0", "10"))


class TestRefusals(LedgerTestCase):
    def test_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "3")
        ledger.reserve("b", "5")
        message = self.assert_refused(
            ledger, BudgetExceededError, ledger.reserve, "c", "2.01"
        )
        self.assertEqual(message, "cannot reserve 2.01 for step 'c': only 2.00 available")
        ledger.reserve("c", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0"))

    def test_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assert_refused(ledger, BudgetExceededError, ledger.settle, "a", "4.01")
        self.assertEqual(ledger.settle("a", "4").status, "settled")

    def test_duplicate_reservation_in_every_state(self) -> None:
        ledger = run_workflow()
        ledger.reserve("open", "1")
        for step_id in ("open", "plan", "build"):
            with self.subTest(step_id=step_id):
                self.assert_refused(
                    ledger, InvalidTransitionError, ledger.reserve, step_id, "1"
                )

    def test_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        message = self.assert_refused(
            ledger, InvalidTransitionError, ledger.settle, "ghost", "1"
        )
        self.assertEqual(message, "cannot settle step 'ghost': not reserved")
        self.assert_refused(ledger, InvalidTransitionError, ledger.release, "ghost")

    def test_closed_steps_cannot_be_closed_again(self) -> None:
        ledger = run_workflow()
        for step_id in ("plan", "build"):
            with self.subTest(step_id=step_id):
                self.assert_refused(
                    ledger, InvalidTransitionError, ledger.settle, step_id, "1"
                )
                self.assert_refused(ledger, InvalidTransitionError, ledger.release, step_id)

    def test_invalid_step_ids(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assert_refused(ledger, ValueError, ledger.reserve, " ", "1")
        self.assert_refused(ledger, TypeError, ledger.reserve, 1, "1")

    def test_error_hierarchy(self) -> None:
        for error in (BudgetExceededError, InvalidTransitionError):
            self.assertTrue(issubclass(error, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestReporting(LedgerTestCase):
    def test_snapshot_dict(self) -> None:
        self.assertEqual(
            list(run_workflow().snapshot().to_dict().items()),
            [("cap", "10.00"), ("reserved", "0.00"), ("settled", "2.50"), ("available", "7.50")],
        )

    def test_audit_log_is_ordered_with_running_balances(self) -> None:
        log = run_workflow().audit_log
        self.assertEqual(
            [
                (e.sequence, e.action, e.step_id, str(e.reserved), str(e.settled), str(e.released))
                for e in log
            ],
            [
                (1, "reserve", "plan", "4.00", "0.00", "0.00"),
                (2, "reserve", "build", "5.00", "0.00", "0.00"),
                (3, "settle", "plan", "0.00", "2.50", "1.50"),
                (4, "release", "build", "0.00", "0.00", "5.00"),
            ],
        )
        self.assertEqual(
            [entry.balance for entry in log],
            [
                balance("10", "4", "0", "6"),
                balance("10", "9", "0", "1"),
                balance("10", "5", "2.50", "2.50"),
                balance("10", "0", "2.50", "7.50"),
            ],
        )

    def test_output_is_deterministic(self) -> None:
        first, second = (
            json.dumps([entry.to_dict() for entry in run_workflow().audit_log])
            for _ in range(2)
        )
        self.assertEqual(first, second)

    def test_reconcile(self) -> None:
        ledger = run_workflow()
        ledger.reserve("z", "1")
        ledger.reserve("a", "2")
        self.assertEqual(
            ledger.reconcile().to_dict(),
            {
                "balance": {
                    "cap": "10.00",
                    "reserved": "3.00",
                    "settled": "2.50",
                    "available": "4.50",
                },
                "total_held": "12.00",
                "total_released": "6.50",
                "open_steps": ["z", "a"],
                "balanced": True,
            },
        )

    def test_reconcile_detects_drift(self) -> None:
        ledger = run_workflow()
        ledger._settled += Decimal("0.01")
        self.assertFalse(ledger.reconcile().balanced)


if __name__ == "__main__":
    unittest.main()
