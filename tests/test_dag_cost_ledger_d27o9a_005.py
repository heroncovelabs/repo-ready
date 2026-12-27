import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_005 import (
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    UnknownStepError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class CentRoundingTests(unittest.TestCase):
    def test_half_up_rounds_to_cent(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.005")
        ledger.reserve("b", "0.015")
        ledger.reserve("c", "1.994")
        self.assertEqual(ledger.reconcile().holds_usd, D("2.02"))
        self.assertEqual(ledger.balance().reserved_usd, D("2.02"))

    def test_settle_charge_is_rounded_half_up(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.555")
        self.assertEqual(ledger.balance().settled_usd, D("0.56"))
        self.assertEqual(ledger.balance().available_usd, D("9.44"))

    def test_int_and_str_inputs_are_exact(self) -> None:
        ledger = WorkflowCostLedger(3)
        ledger.reserve("a", "0.10")
        ledger.reserve("b", 1)
        self.assertEqual(ledger.balance().cap_usd, D("3.00"))
        self.assertEqual(ledger.balance().reserved_usd, D("1.10"))
        self.assertEqual(ledger.balance().available_usd, D("1.90"))

    def test_float_amount_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-1")

    def test_non_finite_amount_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "Infinity")


class ReservationCapTests(unittest.TestCase):
    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.balance().available_usd, D("0.00"))

    def test_reserve_over_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.99")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.02")
        self.assertEqual(ledger.balance().reserved_usd, D("4.99"))
        self.assertEqual(ledger.balance().available_usd, D("0.01"))

    def test_negative_reserve_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())


class SettlementTests(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "2.50")
        snap = ledger.balance()
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("2.50"))
        self.assertEqual(snap.available_usd, D("7.50"))
        report = ledger.reconcile()
        self.assertEqual(report.released_usd, D("1.50"))
        self.assertEqual(report.excess_usd, D("0.00"))
        self.assertTrue(report.balanced)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        report = ledger.reconcile()
        self.assertEqual(report.released_usd, D("0.00"))
        self.assertEqual(report.settled_usd, D("4.00"))
        self.assertTrue(report.balanced)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "5.00")  # excess 1.00, free budget is 3.00
        snap = ledger.balance()
        self.assertEqual(snap.settled_usd, D("5.00"))
        self.assertEqual(snap.reserved_usd, D("3.00"))
        self.assertEqual(snap.available_usd, D("2.00"))
        report = ledger.reconcile()
        self.assertEqual(report.excess_usd, D("1.00"))
        self.assertTrue(report.balanced)

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.50")  # free budget is 0.50
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "4.51")
        self.assertEqual(ledger.step_state("a"), "open")
        self.assertEqual(ledger.balance().settled_usd, D("0.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_charge_above_hold_exactly_to_cap_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "10.00")
        self.assertEqual(ledger.balance().available_usd, D("0.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_zero_charge_releases_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.reconcile().released_usd, D("4.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_negative_charge_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.step_state("a"), "open")


class ReleaseTests(unittest.TestCase):
    def test_release_frees_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.release("a")
        snap = ledger.balance()
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("10.00"))
        self.assertEqual(ledger.reconcile().released_usd, D("4.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_still_open_hold_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "1.25")
        report = ledger.reconcile()
        self.assertEqual(report.on_hold_usd, D("5.25"))
        self.assertTrue(report.balanced)

    def test_mixed_steps_reconcile_after_each_step(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        steps = [
            ("reserve", "below", "5.00", None),
            ("reserve", "exact", "3.00", None),
            ("reserve", "above", "2.00", None),
            ("reserve", "released", "1.00", None),
            ("reserve", "open", "4.00", None),
            ("settle", "below", "3.10", None),
            ("settle", "exact", "3.00", None),
            ("settle", "above", "2.75", None),
            ("release", "released", None, None),
        ]
        for action, step, amount, _ in steps:
            if action == "reserve":
                ledger.reserve(step, amount)
            elif action == "settle":
                ledger.settle(step, amount)
            else:
                ledger.release(step)
            self.assertTrue(ledger.reconcile().balanced, msg=f"after {action} {step}")
        report = ledger.reconcile()
        self.assertEqual(report.holds_usd, D("15.00"))
        self.assertEqual(report.excess_usd, D("0.75"))
        self.assertEqual(report.settled_usd, D("8.85"))
        self.assertEqual(report.released_usd, D("1.00") + D("1.90"))
        self.assertEqual(report.on_hold_usd, D("4.00"))


class InvalidTransitionTests(unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.balance().reserved_usd, D("1.00"))

    def test_reserve_after_settlement_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_release_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")

    def test_settle_twice_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.50")
        self.assertEqual(ledger.balance().settled_usd, D("0.50"))

    def test_release_after_settle_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_settle_after_release_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.00")

    def test_empty_step_id_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1.00")


class SnapshotAndAuditTests(unittest.TestCase):
    def test_snapshot_fields_and_dict(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "3.00")
        self.assertEqual(
            ledger.balance().to_dict(),
            {
                "cap_usd": "10.00",
                "reserved_usd": "0.00",
                "settled_usd": "3.00",
                "available_usd": "7.00",
            },
        )

    def test_audit_log_is_ordered_and_records_balances(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "5.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount_usd, D("5.00"))
        self.assertEqual(log[2].balance.settled_usd, D("5.00"))
        self.assertEqual(log[3].balance.available_usd, D("5.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log, ())

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("10.00")
            ledger.reserve("a", "1.005")
            ledger.settle("a", "2.00")
            return tuple(tuple(e.balance.to_dict().items()) for e in ledger.audit_log)

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
