import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d25o6a_065 import (
    BalanceSnapshot,
    DagCostLedger,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
)


def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


def run_workflow() -> DagCostLedger:
    ledger = DagCostLedger("10.00")
    ledger.reserve("plan", "4.00")
    ledger.reserve("build", "5.00")
    ledger.settle("plan", "2.75")
    ledger.release("build")
    ledger.reserve("test", "1.50")
    return ledger


class LedgerTestCase(unittest.TestCase):
    def assert_refused(self, ledger: DagCostLedger, error: type, operation, *args) -> None:
        """The operation raises ``error`` and changes nothing."""
        before = (ledger.snapshot(), ledger.steps, ledger.audit_log, ledger.released)
        with self.assertRaises(error):
            operation(*args)
        after = (ledger.snapshot(), ledger.steps, ledger.audit_log, ledger.released)
        self.assertEqual(after, before)


class TestAmounts(LedgerTestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        cases = {"1.004": "1.00", "1.005": "1.01", "1.015": "1.02", "1.025": "1.03", "2": "2.00"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                ledger = DagCostLedger("10")
                self.assertEqual(str(ledger.reserve("a", raw).amount), expected)
                self.assertEqual(str(ledger.settle("a", raw).amount), expected)

    def test_cap_rounds_down(self) -> None:
        ledger = DagCostLedger("10.009")
        self.assertEqual(str(ledger.workflow_cap_usd), "10.00")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "a", "10.005")

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = DagCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
        self.assertEqual(ledger.snapshot(), balance("1.00", "1.00", "0.00", "0.00"))

    def test_independent_of_ambient_context(self) -> None:
        with localcontext() as context:
            context.prec = 2
            ledger = DagCostLedger("12345.67")
            ledger.reserve("a", "1234.56")
            ledger.settle("a", "1000.01")
            snapshot = ledger.snapshot()
        self.assertEqual(snapshot, balance("12345.67", "0.00", "1000.01", "11345.66"))
        self.assertEqual(ledger.released, Decimal("234.55"))

    def test_rejects_non_decimal_types(self) -> None:
        for bad in (1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    DagCostLedger(bad)
                ledger = DagCostLedger("10")
                self.assert_refused(ledger, TypeError, ledger.reserve, "a", bad)
                ledger.reserve("a", "1")
                self.assert_refused(ledger, TypeError, ledger.settle, "a", bad)

    def test_rejects_negative_and_invalid_amounts(self) -> None:
        for bad in ("-1", "-0.001", "abc", "NaN", "Infinity", "1e100"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    DagCostLedger(bad)
                ledger = DagCostLedger("10")
                self.assert_refused(ledger, ValueError, ledger.reserve, "a", bad)
                ledger.reserve("a", "1")
                self.assert_refused(ledger, ValueError, ledger.settle, "a", bad)

    def test_negative_zero_is_normalized(self) -> None:
        entry = DagCostLedger("1").reserve("a", Decimal("-0"))
        self.assertEqual(str(entry.amount), "0.00")


class TestReserve(LedgerTestCase):
    def test_can_reserve_exactly_the_cap(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot(), balance("10.00", "10.00", "0.00", "0.00"))
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "b", "0.01")

    def test_refuses_over_budget_counting_holds_and_charges(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "4")
        ledger.reserve("b", "3")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "c", "3.01")
        ledger.reserve("c", "3.00")
        self.assertEqual(ledger.snapshot(), balance("10.00", "6.00", "4.00", "0.00"))

    def test_rejects_duplicates_in_every_state(self) -> None:
        ledger = run_workflow()
        for step_id in ("test", "plan", "build"):
            with self.subTest(step_id=step_id):
                self.assert_refused(
                    ledger, DuplicateReservationError, ledger.reserve, step_id, "0.01"
                )

    def test_rejects_bad_step_ids(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, ValueError, ledger.reserve, " ", "1")
        self.assert_refused(ledger, TypeError, ledger.reserve, 1, "1")


class TestSettleAndRelease(LedgerTestCase):
    def test_settlement_refunds_remainder(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10")
        entry = ledger.settle("a", "3.335")
        self.assertEqual(entry.amount, Decimal("3.34"))
        self.assertEqual(entry.released, Decimal("6.66"))
        self.assertEqual(ledger.released, Decimal("6.66"))
        self.assertEqual(ledger.snapshot(), balance("10.00", "0.00", "3.34", "6.66"))
        ledger.reserve("b", "6.66")

    def test_full_and_zero_settlement(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("full", "4")
        ledger.reserve("free", "6")
        self.assertEqual(ledger.settle("full", "4").released, Decimal("0"))
        self.assertEqual(ledger.settle("free", "0").released, Decimal("6"))
        self.assertEqual(ledger.snapshot(), balance("10.00", "0.00", "4.00", "6.00"))

    def test_refuses_charge_above_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        self.assert_refused(ledger, OverBudgetError, ledger.settle, "a", "4.01")
        ledger.settle("a", "4")

    def test_release_returns_whole_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        entry = ledger.release("a")
        self.assertEqual((entry.amount, entry.released), (Decimal("4"), Decimal("4")))
        self.assertEqual(ledger.snapshot(), balance("10.00", "0.00", "0.00", "10.00"))

    def test_rejects_unreserved_step(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, InvalidTransitionError, ledger.settle, "a", "1")
        self.assert_refused(ledger, InvalidTransitionError, ledger.release, "a")

    def test_rejects_closing_a_closed_step(self) -> None:
        ledger = run_workflow()
        for step_id in ("plan", "build"):
            with self.subTest(step_id=step_id):
                self.assert_refused(ledger, InvalidTransitionError, ledger.settle, step_id, "0")
                self.assert_refused(ledger, InvalidTransitionError, ledger.release, step_id)

    def test_errors_share_a_base_class(self) -> None:
        for error in (OverBudgetError, DuplicateReservationError, InvalidTransitionError):
            self.assertTrue(issubclass(error, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestReporting(LedgerTestCase):
    def test_audit_log_is_ordered_with_running_balances(self) -> None:
        log = run_workflow().audit_log
        self.assertEqual(
            [
                (e.sequence, e.event, e.step_id, str(e.amount), str(e.released))
                for e in log
            ],
            [
                (1, "reserve", "plan", "4.00", "0.00"),
                (2, "reserve", "build", "5.00", "0.00"),
                (3, "settle", "plan", "2.75", "1.25"),
                (4, "release", "build", "5.00", "5.00"),
                (5, "reserve", "test", "1.50", "0.00"),
            ],
        )
        self.assertEqual(
            [e.balance for e in log],
            [
                balance("10.00", "4.00", "0.00", "6.00"),
                balance("10.00", "9.00", "0.00", "1.00"),
                balance("10.00", "5.00", "2.75", "2.25"),
                balance("10.00", "0.00", "2.75", "7.25"),
                balance("10.00", "1.50", "2.75", "5.75"),
            ],
        )

    def test_snapshot_dict(self) -> None:
        self.assertEqual(
            list(run_workflow().snapshot().to_dict().items()),
            [("cap", "10.00"), ("reserved", "1.50"), ("settled", "2.75"), ("available", "5.75")],
        )

    def test_output_is_deterministic_json(self) -> None:
        def dump(ledger: DagCostLedger) -> str:
            log = [entry.to_dict() for entry in ledger.audit_log]
            return json.dumps([log, ledger.reconcile().to_dict()])

        self.assertEqual(dump(run_workflow()), dump(run_workflow()))

    def test_reconcile_reports_open_and_closed_steps(self) -> None:
        ledger = run_workflow()
        report = ledger.reconcile()
        self.assertTrue(report.is_balanced)
        self.assertEqual(report.balance, ledger.snapshot())
        self.assertEqual(report.total_held, Decimal("10.50"))
        self.assertEqual(report.total_released, Decimal("6.25"))
        self.assertEqual(report.open_steps, ("test",))
        self.assertEqual(
            [(s.step_id, s.status) for s in report.steps],
            [("plan", "settled"), ("build", "released"), ("test", "reserved")],
        )
        ledger.settle("test", "1.50")
        self.assertEqual(ledger.reconcile().open_steps, ())

    def test_reconcile_detects_drift(self) -> None:
        ledger = run_workflow()
        ledger._settled += Decimal("0.01")
        self.assertFalse(ledger.reconcile().is_balanced)


if __name__ == "__main__":
    unittest.main()
