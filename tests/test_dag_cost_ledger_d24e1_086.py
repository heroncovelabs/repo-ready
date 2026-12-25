import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d24e1_086 import (
    BalanceSnapshot,
    DagCostLedger,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
)


def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available)
    )


class LedgerTestCase(unittest.TestCase):
    def assert_refused(self, ledger, error, operation, *args) -> None:
        """The operation raises ``error`` and changes nothing."""
        before = (ledger.snapshot(), ledger.steps, ledger.audit_log, ledger.released)
        with self.assertRaises(error):
            operation(*args)
        after = (ledger.snapshot(), ledger.steps, ledger.audit_log, ledger.released)
        self.assertEqual(after, before)


class TestAmounts(LedgerTestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        cases = {"1.004": "1.00", "1.005": "1.01", "1.015": "1.02", "2": "2.00", "-0": "0.00"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                ledger = DagCostLedger("10")
                self.assertEqual(str(ledger.reserve("a", raw).held), expected)
                self.assertEqual(str(ledger.settle("a", raw).settled), expected)

    def test_cap_rounds_down(self) -> None:
        self.assertEqual(str(DagCostLedger("10.009").workflow_cap_usd), "10.00")

    def test_sums_are_exact(self) -> None:
        ledger = DagCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot(), balance("0.30", "0.30", "0.00", "0.00"))

    def test_ignores_ambient_decimal_precision(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = DagCostLedger("123456.78")
            ledger.reserve("a", "100000.01")
            ledger.settle("a", "99999.99")
            snapshot = ledger.snapshot()
        self.assertEqual(snapshot, balance("123456.78", "0.00", "99999.99", "23456.79"))

    def test_balances_are_decimals(self) -> None:
        ledger = DagCostLedger(5)
        ledger.reserve("a", 2)
        for value in vars(ledger.snapshot()).values():
            self.assertIsInstance(value, Decimal)

    def test_rejects_non_decimal_types(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        for bad in (1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    DagCostLedger(bad)
                self.assert_refused(ledger, TypeError, ledger.reserve, "b", bad)
                self.assert_refused(ledger, TypeError, ledger.settle, "a", bad)

    def test_rejects_negative_and_invalid_amounts(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        for bad in ("-1", "-0.001", "abc", "NaN", "sNaN", "Infinity", "1e40"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    DagCostLedger(bad)
                self.assert_refused(ledger, ValueError, ledger.reserve, "b", bad)
                self.assert_refused(ledger, ValueError, ledger.settle, "a", bad)


class TestBudget(LedgerTestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "6.00")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "b", "4.01")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0"))

    def test_settled_charges_still_count_against_cap(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "6")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "b", "4.01")

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        self.assert_refused(ledger, OverBudgetError, ledger.settle, "a", "5.01")

    def test_partial_settlement_refunds_remainder(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10")
        step = ledger.settle("a", "3.335")
        self.assertEqual(step.status, "settled")
        self.assertEqual((step.settled, step.released), (Decimal("3.34"), Decimal("6.66")))
        self.assertEqual(ledger.released, Decimal("6.66"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "3.34", "6.66"))
        ledger.reserve("b", "6.66")

    def test_release_returns_full_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "7")
        step = ledger.release("a")
        self.assertEqual((step.status, step.released), ("released", Decimal("7")))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "0", "10"))


class TestTransitions(LedgerTestCase):
    def test_refuses_duplicate_reservation_in_any_state(self) -> None:
        ledger = DagCostLedger("10")
        for step in ("open", "settled", "released"):
            ledger.reserve(step, "1")
        ledger.settle("settled", "1")
        ledger.release("released")
        for step in ("open", "settled", "released"):
            with self.subTest(step=step):
                self.assert_refused(
                    ledger, DuplicateReservationError, ledger.reserve, step, "1"
                )

    def test_refuses_unreserved_step(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, UnreservedStepError, ledger.settle, "a", "1")
        self.assert_refused(ledger, UnreservedStepError, ledger.release, "a")

    def test_closed_steps_are_final(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        for step in ("a", "b"):
            with self.subTest(step=step):
                self.assert_refused(ledger, InvalidTransitionError, ledger.settle, step, "0")
                self.assert_refused(ledger, InvalidTransitionError, ledger.release, step)

    def test_rejects_bad_step_ids(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, ValueError, ledger.reserve, " ", "1")
        self.assert_refused(ledger, TypeError, ledger.reserve, 1, "1")

    def test_errors_share_a_base_class(self) -> None:
        for error in (
            DuplicateReservationError,
            InvalidTransitionError,
            OverBudgetError,
            UnreservedStepError,
        ):
            self.assertTrue(issubclass(error, LedgerError))


class TestReporting(LedgerTestCase):
    def build(self) -> DagCostLedger:
        ledger = DagCostLedger("10")
        ledger.reserve("z", "4")
        ledger.reserve("a", "3")
        ledger.settle("z", "2.50")
        ledger.release("a")
        ledger.reserve("m", "1")
        return ledger

    def test_audit_log_is_ordered_with_running_balances(self) -> None:
        log = self.build().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, str(e.amount), str(e.released)) for e in log],
            [
                (1, "reserve", "z", "4.00", "0.00"),
                (2, "reserve", "a", "3.00", "0.00"),
                (3, "settle", "z", "2.50", "1.50"),
                (4, "release", "a", "3.00", "3.00"),
                (5, "reserve", "m", "1.00", "0.00"),
            ],
        )
        self.assertEqual(
            [e.balance for e in log],
            [
                balance("10", "4", "0", "6"),
                balance("10", "7", "0", "3"),
                balance("10", "3", "2.5", "4.5"),
                balance("10", "0", "2.5", "7.5"),
                balance("10", "1", "2.5", "6.5"),
            ],
        )

    def test_output_is_deterministic(self) -> None:
        def render(ledger: DagCostLedger) -> str:
            return json.dumps([e.to_dict() for e in ledger.audit_log])

        self.assertEqual(render(self.build()), render(self.build()))
        self.assertEqual(
            json.dumps(self.build().snapshot().to_dict()),
            '{"cap": "10.00", "reserved": "1.00", "settled": "2.50", "available": "6.50"}',
        )

    def test_step_records_keep_reservation_order(self) -> None:
        steps = self.build().steps
        self.assertEqual([step.step_id for step in steps], ["z", "a", "m"])
        self.assertEqual(steps[0].to_dict(), {
            "step_id": "z",
            "status": "settled",
            "held": "4.00",
            "settled": "2.50",
            "released": "1.50",
        })

    def test_reconcile_accounts_for_every_hold(self) -> None:
        result = self.build().reconcile()
        self.assertTrue(result.balanced)
        self.assertEqual(result.held, Decimal("8.00"))
        self.assertEqual(result.outstanding, Decimal("1.00"))
        self.assertEqual(result.settled, Decimal("2.50"))
        self.assertEqual(result.released, Decimal("4.50"))
        self.assertEqual(result.open_steps, ("m",))

    def test_reconcile_detects_drift(self) -> None:
        ledger = self.build()
        ledger._settled += Decimal("0.01")
        self.assertFalse(ledger.reconcile().balanced)


if __name__ == "__main__":
    unittest.main()
