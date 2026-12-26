import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_041 import (
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
)


class _Base(unittest.TestCase):
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced, report)
        # The available figure must equal cap minus holds and settled charges.
        snap = ledger.snapshot()
        self.assertEqual(snap.available, snap.cap - snap.reserved - snap.settled)


class CentRoundingTests(_Base):
    def test_half_up_to_cents_on_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.005")
        ledger.reserve("b", "0.004")
        ledger.reserve("c", Decimal("1.005"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.02"))
        self.assertBalanced(ledger)

    def test_half_up_on_actual_charge(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.995")  # rounds to 1.00, exact hold, no refund
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(ledger.reconcile().total_released, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_cap_rounds_to_cents(self) -> None:
        self.assertEqual(WorkflowCostLedger("2.345").snapshot().cap, Decimal("2.35"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class PartialRefundTests(_Base):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "2.50")
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("7.50"))
        report = ledger.reconcile()
        self.assertEqual(report.total_released, Decimal("1.50"))
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.00")
        self.assertEqual(ledger.reconcile().total_released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("7.00"))
        self.assertBalanced(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertBalanced(ledger)

    def test_still_open_hold_is_counted_as_reserved(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("2.00"))
        self.assertEqual(snap.available, Decimal("7.00"))
        self.assertBalanced(ledger)


class ExcessChargeTests(_Base):
    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")  # available now 4.00
        snap = ledger.settle("a", "5.00")  # excess 1.00 <= free 4.00
        self.assertEqual(snap.settled, Decimal("5.00"))
        self.assertEqual(snap.reserved, Decimal("2.00"))
        self.assertEqual(snap.available, Decimal("3.00"))
        report = ledger.reconcile()
        self.assertEqual(report.total_excess, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available 1.00
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)
        # The hold is still open and can be settled within budget.
        ledger.settle("a", "5.00")
        self.assertBalanced(ledger)

    def test_excess_exactly_covered_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available 1.00
        snap = ledger.settle("a", "5.00")  # excess 1.00 == free 1.00
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_excess_on_otherwise_unused_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "9.99")
        ledger.settle("a", "10.00")  # excess 0.01 fits in free 0.01
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)


class OverBudgetRefusalTests(_Base):
    def test_hold_over_available_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertBalanced(ledger)

    def test_hold_exactly_available_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertBalanced(ledger)

    def test_hold_over_cap_refused_on_empty_ledger(self) -> None:
        with self.assertRaises(BudgetExceededError):
            WorkflowCostLedger("1.00").reserve("a", "1.01")


class InvalidInputTests(_Base):
    def test_negative_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_actual_rejected_and_hold_stays_open(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1")

    def test_non_str_step_id_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger("10").reserve(1, "1")  # type: ignore[arg-type]

    def test_garbage_amount_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("10").reserve("a", "abc")

    def test_bool_amount_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger("10").reserve("a", True)


class InvalidTransitionTests(_Base):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_reserve_after_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())
        self.assertBalanced(ledger)

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        before = ledger.snapshot()
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)

    def test_is_a_ledger_error(self) -> None:
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))


class SnapshotAndAuditTests(_Base):
    def test_snapshot_as_dict_is_deterministic_strings(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.50")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_complete(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "5.00")  # excess 1.00
        ledger.settle("b", "0.50")  # refund 1.50
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"),
                          ("settle", "a"), ("settle", "b")])
        self.assertEqual(log[2].amount, Decimal("5.00"))
        self.assertEqual(log[2].excess, Decimal("1.00"))
        self.assertEqual(log[2].released, Decimal("0.00"))
        self.assertEqual(log[3].released, Decimal("1.50"))
        self.assertEqual(log[3].excess, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_failed_transitions_not_logged(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1.00")
        for action in (
            lambda: ledger.reserve("a", "1.00"),
            lambda: ledger.reserve("b", "99"),
            lambda: ledger.settle("zzz", "1"),
        ):
            with self.assertRaises(LedgerError):
                action()
        self.assertEqual(len(ledger.audit_log), 1)

    def test_identical_sequences_produce_identical_output(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "3.333")
            ledger.settle("a", "2.50")
            return ledger.audit_log, ledger.snapshot()

        self.assertEqual(run(), run())


class ReconciliationMatrixTests(_Base):
    """Reconcile after every kind of step: below, at, above hold, released, open."""

    def test_reconcile_after_each_step_kind(self) -> None:
        ledger = WorkflowCostLedger("20")
        self.assertBalanced(ledger)
        ledger.reserve("below", "5.00")
        self.assertBalanced(ledger)
        ledger.reserve("at", "4.00")
        self.assertBalanced(ledger)
        ledger.reserve("above", "3.00")
        self.assertBalanced(ledger)
        ledger.reserve("released", "2.00")
        self.assertBalanced(ledger)
        ledger.settle("below", "3.00")   # charged below hold
        self.assertBalanced(ledger)
        ledger.settle("at", "4.00")      # charged exactly at hold
        self.assertBalanced(ledger)
        ledger.settle("above", "3.50")   # charged above hold (excess 0.50)
        self.assertBalanced(ledger)
        ledger.settle("released", "0")   # fully released
        self.assertBalanced(ledger)
        ledger.reserve("open", "1.00")   # still open
        self.assertBalanced(ledger)

        report = ledger.reconcile()
        self.assertEqual(report.total_holds, Decimal("15.00"))
        self.assertEqual(report.total_excess, Decimal("0.50"))
        self.assertEqual(report.total_settled, Decimal("10.50"))
        self.assertEqual(report.total_released, Decimal("4.00"))
        self.assertEqual(report.still_on_hold, Decimal("1.00"))
        self.assertEqual(
            report.total_holds + report.total_excess,
            report.total_settled + report.total_released + report.still_on_hold,
        )

    def test_reconcile_with_excess_and_refused_excess(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "6.00")
        self.assertBalanced(ledger)
        ledger.settle("a", "5.00")
        self.assertBalanced(ledger)
        ledger.settle("b", "5.00")
        self.assertBalanced(ledger)


if __name__ == "__main__":
    unittest.main()
