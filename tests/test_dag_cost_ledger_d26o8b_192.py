import dataclasses
import json
import unittest
from decimal import ROUND_UP, Decimal, localcontext

from repo_ready.dag_cost_ledger_d26o8b_192 import (
    AuditAction,
    BalanceSnapshot,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    ReservationExceededError,
    StepRecord,
    StepState,
    UnreservedStepError,
    WorkflowCostLedger,
    render_ledger_json,
)


def balances(ledger: WorkflowCostLedger) -> tuple[str, ...]:
    """Return (cap, reserved, settled, released, available) as strings."""
    return tuple(ledger.snapshot().to_dict().values())


def sample_ledger() -> WorkflowCostLedger:
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("plan", "2.50")
    ledger.reserve("build", "4.00")
    ledger.settle("plan", "1.75")
    ledger.reserve("audit", "1.00")
    ledger.release("audit")
    return ledger


class LedgerTestCase(unittest.TestCase):
    def assert_refused(
        self,
        ledger: WorkflowCostLedger,
        error: type[Exception],
        method: str,
        *args: object,
    ) -> None:
        """Assert the call raises exactly ``error`` and changes nothing."""
        before = render_ledger_json(ledger)
        with self.assertRaises(error) as caught:
            getattr(ledger, method)(*args)
        self.assertIs(type(caught.exception), error)
        self.assertEqual(render_ledger_json(ledger), before)


class TestBalances(LedgerTestCase):
    def test_new_ledger_is_fully_available(self) -> None:
        ledger = WorkflowCostLedger("25")
        self.assertEqual(ledger.workflow_cap_usd, Decimal("25.00"))
        self.assertEqual(balances(ledger), ("25.00", "0.00", "0.00", "0.00", "25.00"))

    def test_accepts_decimal_int_and_str(self) -> None:
        ledger = WorkflowCostLedger(Decimal("10"))
        ledger.reserve("a", 1)
        ledger.reserve("b", "2.5")
        ledger.reserve("c", Decimal("0.25"))
        self.assertEqual(balances(ledger), ("10.00", "3.75", "0.00", "0.00", "6.25"))
        for value in dataclasses.astuple(ledger.snapshot()):
            self.assertIsInstance(value, Decimal)

    def test_reserve_places_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(balances(ledger), ("10.00", "4.00", "0.00", "0.00", "6.00"))
        self.assertEqual(ledger.step("a"), StepRecord("a", StepState.HELD, Decimal("4.00")))
        self.assertEqual(ledger.step("a").outstanding, Decimal("4.00"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        entry = ledger.settle("a", "2.75")
        self.assertEqual(entry.amount, Decimal("2.75"))
        self.assertEqual(entry.released, Decimal("1.25"))
        self.assertEqual(balances(ledger), ("10.00", "3.00", "2.75", "1.25", "4.25"))
        step = ledger.step("a")
        self.assertIs(step.state, StepState.SETTLED)
        self.assertEqual(step.reserved, Decimal("4.00"))
        self.assertEqual(step.outstanding, Decimal("0.00"))

    def test_refund_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        ledger.reserve("b", "3")
        self.assertEqual(balances(ledger), ("5.00", "3.00", "2.00", "3.00", "0.00"))

    def test_exact_settlement_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5").released, Decimal("0.00"))
        self.assertEqual(balances(ledger), ("5.00", "0.00", "5.00", "0.00", "0.00"))

    def test_zero_settlement_refunds_everything(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", 0)
        self.assertIs(ledger.step("a").state, StepState.SETTLED)
        self.assertEqual(balances(ledger), ("5.00", "0.00", "0.00", "5.00", "5.00"))

    def test_release_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.release("a").released, Decimal("3.00"))
        self.assertIs(ledger.step("a").state, StepState.RELEASED)
        self.assertEqual(balances(ledger), ("5.00", "0.00", "0.00", "3.00", "5.00"))


class TestRounding(LedgerTestCase):
    def test_holds_round_half_up_to_cents(self) -> None:
        cases = {
            "0.004": "0.00", "0.005": "0.01", "0.015": "0.02", "0.025": "0.03",
            "1.0049999": "1.00", "1.995": "2.00", "1E-50": "0.00", "3E+1": "30.00",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                entry = WorkflowCostLedger("100").reserve("a", raw)
                self.assertEqual(str(entry.amount), expected)

    def test_charge_rounds_half_up_and_refund_stays_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1.00")
        entry = ledger.settle("a", "0.335")
        self.assertEqual(str(entry.amount), "0.34")
        self.assertEqual(str(entry.released), "0.66")

    def test_cap_rounds_down(self) -> None:
        ledger = WorkflowCostLedger("10.009")
        self.assertEqual(str(ledger.workflow_cap_usd), "10.00")
        self.assert_refused(ledger, OverBudgetError, "reserve", "a", "10.005")
        ledger.reserve("a", "10.004")
        self.assertEqual(str(ledger.snapshot().available), "0.00")

    def test_repeated_cents_do_not_drift(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
        self.assertEqual(balances(ledger), ("1.00", "1.00", "0.00", "0.00", "0.00"))

    def test_negative_zero_is_plain_zero(self) -> None:
        ledger = WorkflowCostLedger("-0")
        ledger.reserve("a", "-0.00")
        self.assertEqual(balances(ledger), ("0.00",) * 5)

    def test_large_values_are_exact(self) -> None:
        ledger = WorkflowCostLedger("1E+30")
        ledger.reserve("a", "999999999999999999999999999999.99")
        self.assertEqual(str(ledger.snapshot().available), "0.01")
        ledger.settle("a", "0.01")
        self.assertEqual(
            str(ledger.snapshot().available), "999999999999999999999999999999.99"
        )

    def test_ignores_callers_decimal_context(self) -> None:
        expected = render_ledger_json(sample_ledger())
        with localcontext() as context:
            context.prec = 2
            context.rounding = ROUND_UP
            self.assertEqual(render_ledger_json(sample_ledger()), expected)


class TestRefusals(LedgerTestCase):
    def test_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        self.assert_refused(ledger, OverBudgetError, "reserve", "b", "4.01")
        ledger.reserve("b", "4.00")
        self.assert_refused(ledger, OverBudgetError, "reserve", "c", "0.01")

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        self.assert_refused(ledger, OverBudgetError, "reserve", "b", "3.01")

    def test_zero_cap_allows_only_zero_holds(self) -> None:
        ledger = WorkflowCostLedger(0)
        self.assert_refused(ledger, OverBudgetError, "reserve", "a", "0.01")
        ledger.reserve("a", 0)
        self.assertEqual(balances(ledger), ("0.00",) * 5)

    def test_over_budget_message_names_amounts(self) -> None:
        with self.assertRaisesRegex(
            OverBudgetError, r"cannot reserve 2\.00 for step 'a': only 1\.00 available"
        ):
            WorkflowCostLedger(1).reserve("a", 2)

    def test_duplicate_reservation_in_every_state(self) -> None:
        ledger = sample_ledger()
        for step_id in ("build", "plan", "audit"):
            with self.subTest(step_id=step_id):
                self.assert_refused(
                    ledger, DuplicateReservationError, "reserve", step_id, "0.10"
                )

    def test_unreserved_step(self) -> None:
        ledger = sample_ledger()
        self.assert_refused(ledger, UnreservedStepError, "settle", "ghost", "1")
        self.assert_refused(ledger, UnreservedStepError, "release", "ghost")
        self.assert_refused(ledger, UnreservedStepError, "step", "ghost")

    def test_closed_steps_cannot_change(self) -> None:
        ledger = sample_ledger()
        for step_id in ("plan", "audit"):
            with self.subTest(step_id=step_id):
                self.assert_refused(ledger, InvalidTransitionError, "settle", step_id, "0")
                self.assert_refused(ledger, InvalidTransitionError, "release", step_id)

    def test_charge_above_hold_keeps_hold_active(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        self.assert_refused(ledger, ReservationExceededError, "settle", "a", "2.01")
        ledger.settle("a", "2.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("2.00"))

    def test_invalid_amounts(self) -> None:
        bad_values = (
            "-0.001", "-1", -1, Decimal("-5"), "", "abc", "NaN", "sNaN",
            "Infinity", "-Infinity", "1.1E+30", "1E+999999",
        )
        ledger = sample_ledger()
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidAmountError):
                    WorkflowCostLedger(bad)
                self.assert_refused(ledger, InvalidAmountError, "reserve", "new", bad)
                self.assert_refused(ledger, InvalidAmountError, "settle", "build", bad)

    def test_non_decimal_types(self) -> None:
        ledger = sample_ledger()
        for bad in (1.0, True, None, b"1"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    WorkflowCostLedger(bad)
                self.assert_refused(ledger, TypeError, "reserve", "new", bad)
                self.assert_refused(ledger, TypeError, "settle", "build", bad)

    def test_invalid_step_ids(self) -> None:
        ledger = sample_ledger()
        for blank in ("", " \t"):
            with self.subTest(blank=blank):
                self.assert_refused(ledger, LedgerError, "reserve", blank, "1")
                self.assert_refused(ledger, LedgerError, "settle", blank, "1")
                self.assert_refused(ledger, LedgerError, "release", blank)
        self.assert_refused(ledger, TypeError, "reserve", 7, "1")
        self.assert_refused(ledger, TypeError, "settle", None, "1")

    def test_ledger_errors_are_value_errors(self) -> None:
        for error in (
            InvalidAmountError, OverBudgetError, DuplicateReservationError,
            UnreservedStepError, InvalidTransitionError, ReservationExceededError,
        ):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestAuditLog(LedgerTestCase):
    def test_entries_are_ordered(self) -> None:
        rows = [
            (e.sequence, e.action, e.step_id, str(e.amount), str(e.released),
             str(e.balance.available))
            for e in sample_ledger().audit_log
        ]
        self.assertEqual(rows, [
            (1, AuditAction.OPEN, None, "10.00", "0.00", "10.00"),
            (2, AuditAction.RESERVE, "plan", "2.50", "0.00", "7.50"),
            (3, AuditAction.RESERVE, "build", "4.00", "0.00", "3.50"),
            (4, AuditAction.SETTLE, "plan", "1.75", "0.75", "4.25"),
            (5, AuditAction.RESERVE, "audit", "1.00", "0.00", "3.25"),
            (6, AuditAction.RELEASE, "audit", "0.00", "1.00", "4.25"),
        ])

    def test_every_entry_respects_the_cap(self) -> None:
        for entry in sample_ledger().audit_log:
            with self.subTest(sequence=entry.sequence):
                balance = entry.balance
                self.assertGreaterEqual(balance.available, 0)
                self.assertEqual(
                    balance.reserved + balance.settled + balance.available, balance.cap
                )

    def test_operations_return_the_logged_entry(self) -> None:
        ledger = WorkflowCostLedger("1")
        entry = ledger.reserve("a", "1")
        self.assertIs(ledger.audit_log[-1], entry)
        self.assertEqual(entry.balance, ledger.snapshot())

    def test_earlier_results_are_immutable(self) -> None:
        ledger = WorkflowCostLedger("1")
        log, snapshot = ledger.audit_log, ledger.snapshot()
        ledger.reserve("a", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(snapshot.available, Decimal("1.00"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snapshot.available = Decimal("5")

    def test_entry_to_dict(self) -> None:
        self.assertEqual(sample_ledger().audit_log[3].to_dict(), {
            "sequence": 4,
            "action": "settle",
            "step_id": "plan",
            "amount": "1.75",
            "released": "0.75",
            "balance": {
                "cap": "10.00", "reserved": "4.00", "settled": "1.75",
                "released": "0.75", "available": "4.25",
            },
        })


class TestReconciliation(LedgerTestCase):
    def test_report_matches_step_totals(self) -> None:
        report = sample_ledger().reconcile()
        self.assertTrue(report.is_balanced)
        self.assertEqual(report.open_steps, ("build",))
        self.assertEqual([s.step_id for s in report.steps], ["audit", "build", "plan"])
        self.assertEqual(report.to_dict()["steps"][2], {
            "step_id": "plan", "state": "settled", "reserved": "2.50",
            "settled": "1.75", "released": "0.75", "outstanding": "0.00",
        })

    def test_no_open_steps_once_everything_is_closed(self) -> None:
        ledger = sample_ledger()
        ledger.settle("build", "4")
        report = ledger.reconcile()
        self.assertTrue(report.is_balanced)
        self.assertEqual(report.open_steps, ())
        self.assertEqual(report.balance.reserved, Decimal("0.00"))

    def test_empty_ledger_is_balanced(self) -> None:
        report = WorkflowCostLedger("3").reconcile()
        self.assertTrue(report.is_balanced)
        self.assertEqual(report.steps, ())

    def test_detects_mismatched_balances(self) -> None:
        report = sample_ledger().reconcile()
        for field in dataclasses.fields(BalanceSnapshot):
            with self.subTest(field=field.name):
                wrong = getattr(report.balance, field.name) + Decimal("0.01")
                balance = dataclasses.replace(report.balance, **{field.name: wrong})
                self.assertFalse(dataclasses.replace(report, balance=balance).is_balanced)


class TestRenderLedgerJson(LedgerTestCase):
    def test_round_trips_and_is_deterministic(self) -> None:
        ledger = sample_ledger()
        text = render_ledger_json(ledger)
        self.assertEqual(text, render_ledger_json(sample_ledger()))
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.loads(text), {
            "audit_log": [entry.to_dict() for entry in ledger.audit_log],
            "reconciliation": ledger.reconcile().to_dict(),
        })

    def test_unicode_step_ids(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("построить-🚀", "1")
        data = json.loads(render_ledger_json(ledger))
        self.assertEqual(data["reconciliation"]["open_steps"], ["построить-🚀"])


if __name__ == "__main__":
    unittest.main()
