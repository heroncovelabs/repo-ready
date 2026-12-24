import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d24e1_011 import (
    DagCostLedger,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
)


class LedgerTestCase(unittest.TestCase):
    def assert_balance(
        self, ledger: DagCostLedger, cap: str, reserved: str, settled: str, available: str
    ) -> None:
        # Comparing strings also checks the two-decimal exponent.
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": cap, "reserved": reserved, "settled": settled, "available": available},
        )

    def assert_refused(
        self, ledger: DagCostLedger, error: type[Exception], method: str, *args: object
    ) -> None:
        before = (ledger.snapshot(), ledger.audit_log, ledger.reconcile())
        with self.assertRaises(error):
            getattr(ledger, method)(*args)
        self.assertEqual((ledger.snapshot(), ledger.audit_log, ledger.reconcile()), before)


class TestAmounts(LedgerTestCase):
    def test_holds_and_charges_round_half_up_to_cents(self) -> None:
        cases = [("1.004", "1.00"), ("1.005", "1.01"), ("1.015", "1.02"), ("0.0049", "0.00")]
        for raw, rounded in cases:
            with self.subTest(raw=raw):
                ledger = DagCostLedger("10")
                self.assertEqual(str(ledger.reserve("a", raw).amount), rounded)
                self.assertEqual(str(ledger.settle("a", raw).amount), rounded)

    def test_cap_rounds_down(self) -> None:
        ledger = DagCostLedger("10.009")
        self.assertEqual(str(ledger.workflow_cap_usd), "10.00")
        self.assert_refused(ledger, OverBudgetError, "reserve", "a", "10.005")

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = DagCostLedger("1")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
        self.assert_balance(ledger, "1.00", "1.00", "0.00", "0.00")

    def test_accepts_decimal_int_and_str(self) -> None:
        ledger = DagCostLedger(Decimal("10"))
        ledger.reserve("a", 1)
        ledger.reserve("b", "2.5")
        ledger.reserve("c", Decimal("3.25"))
        self.assert_balance(ledger, "10.00", "6.75", "0.00", "3.25")
        for value in vars(ledger.snapshot()).values():
            self.assertIsInstance(value, Decimal)

    def test_rejects_floats_and_bools(self) -> None:
        for bad in (1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    DagCostLedger(bad)
                ledger = DagCostLedger("10")
                self.assert_refused(ledger, TypeError, "reserve", "a", bad)
                ledger.reserve("a", "1")
                self.assert_refused(ledger, TypeError, "settle", "a", bad)

    def test_rejects_negative_and_invalid_amounts(self) -> None:
        for bad in ("-1", "-0.001", "abc", "NaN", "sNaN", "Infinity", "1E+40"):
            with self.subTest(bad=bad):
                with self.assertRaises(LedgerError):
                    DagCostLedger(bad)
                ledger = DagCostLedger("10")
                self.assert_refused(ledger, LedgerError, "reserve", "a", bad)
                ledger.reserve("a", "1")
                self.assert_refused(ledger, LedgerError, "settle", "a", bad)

    def test_negative_zero_is_zero(self) -> None:
        ledger = DagCostLedger("-0")
        ledger.reserve("a", "-0.00")
        ledger.settle("a", "-0")
        self.assert_balance(ledger, "0.00", "0.00", "0.00", "0.00")

    def test_independent_of_caller_decimal_context(self) -> None:
        with localcontext() as context:
            context.prec = 2
            ledger = DagCostLedger("123456.78")
            ledger.reserve("a", "100000.01")
            ledger.settle("a", "99999.99")
            self.assert_balance(ledger, "123456.78", "0.00", "99999.99", "23456.79")
            self.assertEqual(str(ledger.released_usd), "0.02")
            self.assertTrue(ledger.reconcile().balanced)


class TestBudget(LedgerTestCase):
    def test_reservation_may_use_the_exact_cap_but_not_more(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "9.99")
        self.assert_refused(ledger, OverBudgetError, "reserve", "b", "0.02")
        ledger.reserve("b", "0.01")
        self.assert_balance(ledger, "10.00", "10.00", "0.00", "0.00")

    def test_settled_charges_keep_consuming_the_cap(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "6")
        self.assert_refused(ledger, OverBudgetError, "reserve", "b", "4.01")

    def test_partial_refund_becomes_available(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "8")
        entry = ledger.settle("a", "5.25")
        self.assertEqual(entry.released, Decimal("2.75"))
        self.assertEqual(ledger.released_usd, Decimal("2.75"))
        self.assert_balance(ledger, "10.00", "0.00", "5.25", "4.75")
        ledger.reserve("b", "4.75")
        self.assert_balance(ledger, "10.00", "4.75", "5.25", "0.00")

    def test_zero_charge_refunds_the_whole_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "8")
        self.assertEqual(ledger.settle("a", 0).released, Decimal("8.00"))
        self.assert_balance(ledger, "10.00", "0.00", "0.00", "10.00")

    def test_overage_must_fit_in_available_balance(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "5")
        self.assert_refused(ledger, OverBudgetError, "settle", "a", "5.01")
        self.assertEqual(ledger.settle("a", "5").released, Decimal("0"))
        self.assert_balance(ledger, "10.00", "5.00", "5.00", "0.00")
        report = ledger.reconcile()
        self.assertEqual(report.overage, Decimal("1.00"))
        self.assertTrue(report.balanced)

    def test_release_returns_the_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a").released, Decimal("4.00"))
        self.assertEqual(ledger.released_usd, Decimal("4.00"))
        self.assert_balance(ledger, "10.00", "0.00", "0.00", "10.00")


class TestTransitions(LedgerTestCase):
    def test_duplicate_reservation_is_refused_in_every_state(self) -> None:
        ledger = DagCostLedger("10")
        for step_id in ("held", "settled", "released"):
            ledger.reserve(step_id, "1")
        ledger.settle("settled", "1")
        ledger.release("released")
        for step_id in ("held", "settled", "released"):
            with self.subTest(step_id=step_id):
                self.assert_refused(
                    ledger, DuplicateReservationError, "reserve", step_id, "1"
                )

    def test_unreserved_step_cannot_be_settled_or_released(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, UnreservedStepError, "settle", "a", "1")
        self.assert_refused(ledger, UnreservedStepError, "release", "a")

    def test_closed_step_cannot_be_settled_or_released_again(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.settle("a", "1")
        ledger.release("b")
        for step_id in ("a", "b"):
            with self.subTest(step_id=step_id):
                self.assert_refused(ledger, InvalidTransitionError, "settle", step_id, "1")
                self.assert_refused(ledger, InvalidTransitionError, "release", step_id)

    def test_invalid_step_ids_are_refused(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, LedgerError, "reserve", " ", "1")
        self.assert_refused(ledger, TypeError, "reserve", 1, "1")


class TestReporting(LedgerTestCase):
    @staticmethod
    def run_workflow() -> DagCostLedger:
        ledger = DagCostLedger("10")
        ledger.reserve("z", "4")
        ledger.reserve("a", "3")
        ledger.reserve("m", "2")
        ledger.settle("a", "1.50")
        ledger.release("z")
        return ledger

    def test_audit_log_is_ordered_with_running_balances(self) -> None:
        rows = [
            (
                entry.sequence,
                entry.event,
                entry.step_id,
                str(entry.amount),
                str(entry.released),
                tuple(entry.balance.to_dict().values()),
            )
            for entry in self.run_workflow().audit_log
        ]
        self.assertEqual(
            rows,
            [
                (1, "open", None, "10.00", "0.00", ("10.00", "0.00", "0.00", "10.00")),
                (2, "reserve", "z", "4.00", "0.00", ("10.00", "4.00", "0.00", "6.00")),
                (3, "reserve", "a", "3.00", "0.00", ("10.00", "7.00", "0.00", "3.00")),
                (4, "reserve", "m", "2.00", "0.00", ("10.00", "9.00", "0.00", "1.00")),
                (5, "settle", "a", "1.50", "1.50", ("10.00", "6.00", "1.50", "2.50")),
                (6, "release", "z", "4.00", "4.00", ("10.00", "2.00", "1.50", "6.50")),
            ],
        )

    def test_equal_operations_serialize_identically(self) -> None:
        def dump(ledger: DagCostLedger) -> str:
            return json.dumps(
                [
                    ledger.snapshot().to_dict(),
                    [entry.to_dict() for entry in ledger.audit_log],
                    ledger.reconcile().to_dict(),
                ]
            )

        self.assertEqual(dump(self.run_workflow()), dump(self.run_workflow()))

    def test_reconcile_reports_totals_and_open_steps(self) -> None:
        ledger = self.run_workflow()
        report = ledger.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.balance, ledger.snapshot())
        self.assertEqual(report.held, Decimal("9.00"))
        self.assertEqual(report.released, Decimal("5.50"))
        self.assertEqual(report.overage, Decimal("0.00"))
        self.assertEqual(report.open_steps, ("m",))
        self.assertEqual(
            [(step.step_id, step.status) for step in report.steps],
            [("z", "released"), ("a", "settled"), ("m", "reserved")],
        )

    def test_reconcile_detects_balances_that_drift_from_the_steps(self) -> None:
        for name in ("_reserved", "_settled", "_released"):
            with self.subTest(name=name):
                ledger = self.run_workflow()
                setattr(ledger, name, getattr(ledger, name) + Decimal("0.01"))
                self.assertFalse(ledger.reconcile().balanced)


if __name__ == "__main__":
    unittest.main()
