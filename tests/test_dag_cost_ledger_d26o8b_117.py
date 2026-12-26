import json
import unittest
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d26o8b_117 import (
    AuditEvent,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    SettlementExceedsHoldError,
    StepStatus,
    UnreservedStepError,
    WorkflowCostLedger,
)


def balances(ledger: WorkflowCostLedger) -> tuple[str, str, str, str, str]:
    """Return (cap, reserved, settled, available, released) as exact strings."""
    snap = ledger.snapshot()
    return (str(snap.cap), str(snap.reserved), str(snap.settled),
            str(snap.available), str(snap.released))


def sample_ledger() -> WorkflowCostLedger:
    """Return a ledger with one settled, one released and one open step."""
    ledger = WorkflowCostLedger("100")
    ledger.reserve("plan", "20")
    ledger.reserve("build", "50")
    ledger.settle("plan", "12.34")
    ledger.release("build")
    ledger.reserve("deploy", "5")
    return ledger


class LedgerTestCase(unittest.TestCase):
    def assert_refused(
        self,
        ledger: WorkflowCostLedger,
        error: type[Exception],
        operation: Callable[..., object],
        *args: object,
    ) -> None:
        """Assert that an operation raises ``error`` and changes nothing."""
        before = (ledger.reconcile(), ledger.audit_log())
        with self.assertRaises(error):
            operation(*args)
        self.assertEqual((ledger.reconcile(), ledger.audit_log()), before)


class TestLifecycle(LedgerTestCase):
    def test_new_ledger_is_fully_available(self) -> None:
        ledger = WorkflowCostLedger(Decimal("100"))
        self.assertEqual(ledger.workflow_cap_usd, Decimal("100"))
        self.assertEqual(balances(ledger), ("100.00", "0.00", "0.00", "100.00", "0.00"))

    def test_reserve_places_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        record = ledger.reserve("plan", 30)
        self.assertIs(record.status, StepStatus.RESERVED)
        self.assertEqual(record.hold, Decimal("30.00"))
        self.assertEqual(ledger.step("plan"), record)
        self.assertEqual(balances(ledger), ("100.00", "30.00", "0.00", "70.00", "0.00"))

    def test_partial_settlement_refunds_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("plan", "30")
        record = ledger.settle("plan", "12.34")
        self.assertIs(record.status, StepStatus.SETTLED)
        self.assertEqual(record.settled, Decimal("12.34"))
        self.assertEqual(record.released, Decimal("17.66"))
        self.assertEqual(balances(ledger), ("100.00", "0.00", "12.34", "87.66", "17.66"))

    def test_settlement_only_touches_its_own_hold(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30")
        ledger.reserve("b", "40")
        ledger.settle("a", "10")
        self.assertEqual(balances(ledger), ("100.00", "40.00", "10.00", "50.00", "20.00"))

    def test_full_settlement_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("30")
        ledger.reserve("plan", "30")
        self.assertEqual(ledger.settle("plan", "30").released, Decimal("0.00"))
        self.assertEqual(balances(ledger), ("30.00", "0.00", "30.00", "0.00", "0.00"))

    def test_zero_settlement_refunds_everything(self) -> None:
        ledger = WorkflowCostLedger("30")
        ledger.reserve("plan", "30")
        record = ledger.settle("plan", 0)
        self.assertIs(record.status, StepStatus.SETTLED)
        self.assertEqual(record.released, Decimal("30.00"))

    def test_release_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("30")
        ledger.reserve("plan", "25")
        record = ledger.release("plan")
        self.assertIs(record.status, StepStatus.RELEASED)
        self.assertEqual(record.settled, Decimal("0.00"))
        self.assertEqual(record.released, Decimal("25.00"))
        self.assertEqual(balances(ledger), ("30.00", "0.00", "0.00", "30.00", "25.00"))

    def test_refunded_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(balances(ledger), ("10.00", "6.00", "4.00", "0.00", "6.00"))


class TestExactAmounts(LedgerTestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        cases = (("0.004", "0.00"), ("0.005", "0.01"), ("1.014", "1.01"),
                 ("1.015", "1.02"), ("1.025", "1.03"), ("1.0249999", "1.02"))
        for raw, expected in cases:
            with self.subTest(raw=raw):
                ledger = WorkflowCostLedger("10")
                self.assertEqual(str(ledger.reserve("held", raw).hold), expected)
                ledger.reserve("charged", "5")
                self.assertEqual(str(ledger.settle("charged", raw).settled), expected)

    def test_cap_rounds_down_so_budget_is_never_inflated(self) -> None:
        ledger = WorkflowCostLedger("10.009")
        self.assertEqual(str(ledger.workflow_cap_usd), "10.00")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "a", "10.01")

    def test_limits_compare_rounded_amounts(self) -> None:
        ledger = WorkflowCostLedger("1")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "a", "1.005")
        ledger.reserve("a", "1.004")
        self.assert_refused(ledger, SettlementExceedsHoldError, ledger.settle, "a", "1.005")
        self.assertEqual(ledger.settle("a", "1.004").settled, Decimal("1.00"))

    def test_many_dimes_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
        self.assertEqual(balances(ledger), ("1.00", "1.00", "0.00", "0.00", "0.00"))
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "extra", "0.01")

    def test_large_values_stay_exact(self) -> None:
        cap = "9" * 26 + ".99"
        ledger = WorkflowCostLedger(cap)
        for index in range(20):
            ledger.reserve(f"step-{index}", cap)
            ledger.settle(f"step-{index}", 0)
        ledger.reserve("cent", "0.01")
        snap = ledger.snapshot()
        self.assertEqual(str(snap.available), "9" * 26 + ".98")
        self.assertEqual(str(snap.released), "1" + "9" * 26 + "9.80")

    def test_ambient_decimal_context_is_ignored(self) -> None:
        expected = sample_ledger().reconcile()
        with localcontext() as context:
            context.prec = 2
            self.assertEqual(sample_ledger().reconcile(), expected)

    def test_negative_zero_is_normalized(self) -> None:
        ledger = WorkflowCostLedger("-0")
        ledger.reserve("free", "-0.00")
        self.assertEqual(balances(ledger), ("0.00", "0.00", "0.00", "0.00", "0.00"))
        self.assertEqual(str(ledger.step("free").hold), "0.00")


class TestRefusals(LedgerTestCase):
    def test_reserving_exactly_the_cap_is_allowed_but_one_cent_more_is_not(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "a", "10.01")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_counts_holds_and_settled_charges(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        ledger.reserve("b", "4")
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "c", "2.01")
        ledger.reserve("c", "2")

    def test_zero_cap_only_allows_free_steps(self) -> None:
        ledger = WorkflowCostLedger(0)
        ledger.reserve("free", 0)
        self.assert_refused(ledger, OverBudgetError, ledger.reserve, "paid", "0.01")

    def test_duplicate_reservation_is_refused_in_every_state(self) -> None:
        ledger = sample_ledger()
        for step_id in ("plan", "build", "deploy"):
            with self.subTest(status=ledger.step(step_id).status):
                self.assert_refused(
                    ledger, DuplicateReservationError, ledger.reserve, step_id, "1")

    def test_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assert_refused(ledger, UnreservedStepError, ledger.settle, "ghost", "1")
        self.assert_refused(ledger, UnreservedStepError, ledger.release, "ghost")
        self.assert_refused(ledger, UnreservedStepError, ledger.step, "ghost")

    def test_closed_steps_cannot_change_again(self) -> None:
        ledger = sample_ledger()
        for step_id in ("plan", "build"):
            with self.subTest(status=ledger.step(step_id).status):
                self.assert_refused(
                    ledger, InvalidTransitionError, ledger.settle, step_id, "1")
                self.assert_refused(
                    ledger, InvalidTransitionError, ledger.release, step_id)

    def test_charge_above_hold_is_refused_and_hold_survives(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        self.assert_refused(ledger, SettlementExceedsHoldError, ledger.settle, "a", "5.01")
        self.assertIs(ledger.settle("a", "5").status, StepStatus.SETTLED)

    def test_error_messages_name_step_and_amounts(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(
            OverBudgetError, r"cannot reserve 11\.00 for step 'a': only 10\.00 available"
        ):
            ledger.reserve("a", "11")

    def test_state_errors_share_a_base_class(self) -> None:
        for error in (OverBudgetError, DuplicateReservationError, UnreservedStepError,
                      InvalidTransitionError, SettlementExceedsHoldError):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestInputValidation(LedgerTestCase):
    def test_invalid_amount_values(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("held", "5")
        for bad in ("-0.01", "-0.001", -1, Decimal("-5"), "abc", "", "NaN", "sNaN",
                    "Infinity", "-Infinity", "1e27", "1e999999"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    WorkflowCostLedger(bad)
                self.assert_refused(ledger, ValueError, ledger.reserve, "new", bad)
                self.assert_refused(ledger, ValueError, ledger.settle, "held", bad)

    def test_invalid_amount_messages(self) -> None:
        for bad, message in (("-1", "must not be negative"), ("abc", "not a valid decimal"),
                             ("NaN", "must be finite"), ("1e27", "too large")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                WorkflowCostLedger(bad)

    def test_invalid_amount_types(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("held", "5")
        for bad in (1.0, True, None, b"1"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    WorkflowCostLedger(bad)
                self.assert_refused(ledger, TypeError, ledger.reserve, "new", bad)
                self.assert_refused(ledger, TypeError, ledger.settle, "held", bad)

    def test_invalid_step_ids(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad, error in (("", ValueError), (" \t", ValueError), (7, TypeError),
                           (None, TypeError)):
            with self.subTest(bad=bad):
                self.assert_refused(ledger, error, ledger.reserve, bad, "1")
                self.assert_refused(ledger, error, ledger.settle, bad, "1")
                self.assert_refused(ledger, error, ledger.release, bad)
                self.assert_refused(ledger, error, ledger.step, bad)


class TestReporting(LedgerTestCase):
    def test_snapshot_to_dict(self) -> None:
        self.assertEqual(sample_ledger().snapshot().to_dict(), {
            "cap": "100.00",
            "reserved": "5.00",
            "settled": "12.34",
            "available": "82.66",
            "released": "57.66",
        })

    def test_snapshot_is_immutable_and_detached(self) -> None:
        ledger = WorkflowCostLedger("10")
        before = ledger.snapshot()
        ledger.reserve("a", "1")
        self.assertEqual(before.reserved, Decimal("0.00"))
        with self.assertRaises(FrozenInstanceError):
            before.reserved = Decimal("9")

    def test_audit_log_is_ordered_with_running_balances(self) -> None:
        log = sample_ledger().audit_log()
        rows = [(e.sequence, e.event, e.step_id, str(e.amount), str(e.released),
                 str(e.balance.available)) for e in log]
        self.assertEqual(rows, [
            (1, AuditEvent.OPEN, None, "100.00", "0.00", "100.00"),
            (2, AuditEvent.RESERVE, "plan", "20.00", "0.00", "80.00"),
            (3, AuditEvent.RESERVE, "build", "50.00", "0.00", "30.00"),
            (4, AuditEvent.SETTLE, "plan", "12.34", "7.66", "37.66"),
            (5, AuditEvent.RELEASE, "build", "0.00", "50.00", "87.66"),
            (6, AuditEvent.RESERVE, "deploy", "5.00", "0.00", "82.66"),
        ])

    def test_balances_always_add_up_to_cap(self) -> None:
        for entry in sample_ledger().audit_log():
            with self.subTest(sequence=entry.sequence):
                balance = entry.balance
                self.assertEqual(
                    balance.reserved + balance.settled + balance.available, balance.cap)

    def test_audit_entry_to_dict(self) -> None:
        self.assertEqual(sample_ledger().audit_log()[3].to_dict(), {
            "sequence": 4,
            "event": "settle",
            "step_id": "plan",
            "amount": "12.34",
            "released": "7.66",
            "balance": {
                "cap": "100.00",
                "reserved": "50.00",
                "settled": "12.34",
                "available": "37.66",
                "released": "7.66",
            },
        })

    def test_reconcile_sorts_steps_and_lists_open_holds(self) -> None:
        ledger = sample_ledger()
        report = ledger.reconcile()
        self.assertFalse(report.is_reconciled)
        self.assertEqual(report.open_step_ids, ("deploy",))
        self.assertEqual([s.step_id for s in report.steps], ["build", "deploy", "plan"])
        self.assertEqual(report.balance, ledger.snapshot())
        ledger.settle("deploy", "5")
        self.assertTrue(ledger.reconcile().is_reconciled)

    def test_reconcile_empty_ledger(self) -> None:
        report = WorkflowCostLedger("1").reconcile()
        self.assertTrue(report.is_reconciled)
        self.assertEqual(report.steps, ())

    def test_reconcile_to_dict(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("étape-✓", "2")
        self.assertEqual(ledger.reconcile().to_dict(), {
            "is_reconciled": False,
            "balance": {
                "cap": "10.00",
                "reserved": "2.00",
                "settled": "0.00",
                "available": "8.00",
                "released": "0.00",
            },
            "steps": [{
                "step_id": "étape-✓",
                "status": "reserved",
                "hold": "2.00",
                "settled": "0.00",
                "released": "0.00",
            }],
            "open_step_ids": ["étape-✓"],
        })

    def test_output_is_deterministic(self) -> None:
        def render() -> str:
            ledger = sample_ledger()
            return json.dumps([
                ledger.reconcile().to_dict(),
                [entry.to_dict() for entry in ledger.audit_log()],
            ])

        self.assertEqual(render(), render())


if __name__ == "__main__":
    unittest.main()
