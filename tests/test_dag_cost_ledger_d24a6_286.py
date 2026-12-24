import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d24a6_286 import (
    BalanceSnapshot,
    DagCostLedger,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
)


def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class LedgerTestCase(unittest.TestCase):
    def assert_refused(self, ledger: DagCostLedger, error: type, method: str, *args) -> None:
        """The call raises ``error`` and changes nothing."""
        before = (ledger.snapshot(), ledger.steps, ledger.audit_log, ledger.released_total)
        with self.assertRaises(error):
            getattr(ledger, method)(*args)
        after = (ledger.snapshot(), ledger.steps, ledger.audit_log, ledger.released_total)
        self.assertEqual(after, before)


class TestAmounts(LedgerTestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        cases = {"1.004": "1.00", "1.005": "1.01", "1.015": "1.02", "1.025": "1.03", "2": "2.00"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                ledger = DagCostLedger("10")
                ledger.reserve("a", raw)
                self.assertEqual(str(ledger.snapshot().reserved), expected)
                ledger.settle("a", raw)
                self.assertEqual(str(ledger.snapshot().settled), expected)

    def test_cap_rounds_down(self) -> None:
        ledger = DagCostLedger("10.009")
        self.assertEqual(str(ledger.workflow_cap_usd), "10.00")
        self.assert_refused(ledger, OverBudgetError, "reserve", "a", "10.005")

    def test_repeated_dimes_sum_exactly(self) -> None:
        ledger = DagCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
            ledger.settle(f"s{index}", "0.10")
        self.assertEqual(ledger.snapshot(), balance("1.00", "0.00", "1.00", "0.00"))

    def test_ambient_decimal_context_does_not_matter(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = DagCostLedger("123456.78")
            ledger.reserve("a", "100000.01")
            ledger.settle("a", "99999.99")
            snapshot = ledger.snapshot()
        self.assertEqual(snapshot, balance("123456.78", "0.00", "99999.99", "23456.79"))

    def test_rejects_non_decimal_types(self) -> None:
        for bad in (1.5, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    DagCostLedger(bad)
                ledger = DagCostLedger("10")
                self.assert_refused(ledger, TypeError, "reserve", "a", bad)
                ledger.reserve("a", "5")
                self.assert_refused(ledger, TypeError, "settle", "a", bad)

    def test_rejects_negative_and_invalid_amounts(self) -> None:
        for bad in ("-1", "-0.001", Decimal("-0.01"), -1, "abc", "NaN", "Infinity", "1E+40"):
            with self.subTest(bad=bad):
                with self.assertRaises(LedgerError):
                    DagCostLedger(bad)
                ledger = DagCostLedger("10")
                self.assert_refused(ledger, LedgerError, "reserve", "a", bad)
                ledger.reserve("a", "5")
                self.assert_refused(ledger, LedgerError, "settle", "a", bad)

    def test_negative_zero_is_normalized(self) -> None:
        self.assertEqual(str(DagCostLedger("-0").workflow_cap_usd), "0.00")


class TestSettlement(LedgerTestCase):
    def test_partial_refund_returns_to_budget(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10")
        entry = ledger.settle("a", "6.35")
        self.assertEqual((entry.settled, entry.released), (Decimal("6.35"), Decimal("3.65")))
        self.assertEqual(ledger.released_total, Decimal("3.65"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "6.35", "3.65"))
        ledger.reserve("b", "3.65")
        self.assertEqual(ledger.snapshot(), balance("10", "3.65", "6.35", "0"))

    def test_full_and_zero_settlement(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("full", "4")
        ledger.reserve("zero", "3")
        self.assertEqual(ledger.settle("full", "4").released, Decimal("0"))
        self.assertEqual(ledger.settle("zero", "0").released, Decimal("3"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "4", "6"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a").released, Decimal("4"))
        self.assertEqual(ledger.snapshot(), balance("10", "0", "0", "10"))
        self.assertEqual(ledger.steps[0].status, "released")


class TestOverBudget(LedgerTestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = DagCostLedger("10.00")
        self.assert_refused(ledger, OverBudgetError, "reserve", "a", "10.01")
        ledger.reserve("a", "6")
        ledger.settle("a", "5")
        ledger.reserve("b", "3")
        self.assert_refused(ledger, OverBudgetError, "reserve", "c", "2.01")
        ledger.reserve("c", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0"))

    def test_refuses_charge_above_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        self.assert_refused(ledger, OverBudgetError, "settle", "a", "5.01")
        ledger.settle("a", "5")


class TestInvalidTransitions(LedgerTestCase):
    def test_unreserved_step(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, InvalidTransitionError, "settle", "a", "1")
        self.assert_refused(ledger, InvalidTransitionError, "release", "a")

    def test_duplicate_reservation(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        self.assert_refused(ledger, InvalidTransitionError, "reserve", "a", "1")

    def test_closed_steps_stay_closed(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("settled", "1")
        ledger.settle("settled", "1")
        ledger.reserve("released", "1")
        ledger.release("released")
        for step_id in ("settled", "released"):
            with self.subTest(step_id=step_id):
                self.assert_refused(ledger, InvalidTransitionError, "reserve", step_id, "1")
                self.assert_refused(ledger, InvalidTransitionError, "settle", step_id, "1")
                self.assert_refused(ledger, InvalidTransitionError, "release", step_id)

    def test_invalid_step_ids(self) -> None:
        ledger = DagCostLedger("10")
        self.assert_refused(ledger, LedgerError, "reserve", " ", "1")
        self.assert_refused(ledger, TypeError, "reserve", 1, "1")


class TestReporting(LedgerTestCase):
    @staticmethod
    def run_workflow() -> DagCostLedger:
        ledger = DagCostLedger("20")
        ledger.reserve("build", "8")
        ledger.reserve("test", "5")
        ledger.settle("build", "6.50")
        ledger.reserve("deploy", "2")
        ledger.release("test")
        return ledger

    def test_snapshot_dict(self) -> None:
        self.assertEqual(
            list(self.run_workflow().snapshot().to_dict().items()),
            [("cap", "20.00"), ("reserved", "2.00"), ("settled", "6.50"), ("available", "11.50")],
        )

    def test_audit_log_is_ordered_with_running_balances(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id) for e in log],
            [
                (1, "reserve", "build"),
                (2, "reserve", "test"),
                (3, "settle", "build"),
                (4, "reserve", "deploy"),
                (5, "release", "test"),
            ],
        )
        self.assertEqual(
            [str(e.balance.available) for e in log],
            ["12.00", "7.00", "8.50", "6.50", "11.50"],
        )

    def test_output_is_deterministic(self) -> None:
        first, second = (
            json.dumps([entry.to_dict() for entry in self.run_workflow().audit_log])
            for _ in range(2)
        )
        self.assertEqual(first, second)

    def test_reconcile_matches_balances(self) -> None:
        self.assertEqual(
            self.run_workflow().reconcile().to_dict(),
            {
                "held": "15.00",
                "settled": "6.50",
                "released": "6.50",
                "outstanding": "2.00",
                "open_steps": ["deploy"],
                "balanced": True,
            },
        )

    def test_reconcile_detects_drift(self) -> None:
        ledger = self.run_workflow()
        ledger._settled += Decimal("0.01")
        self.assertFalse(ledger.reconcile().balanced)


if __name__ == "__main__":
    unittest.main()
