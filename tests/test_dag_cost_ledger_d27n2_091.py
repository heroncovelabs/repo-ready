import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_091 import (
    BalanceSnapshot,
    DagCostLedgerError,
    DuplicateStepError,
    InsufficientBudgetError,
    InvalidAmountError,
    InvalidTransitionError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class ReconcileMixin:
    def assertReconciled(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds {rec.holds_total} + excess {rec.excess_total} != settled "
            f"{rec.settled_total} + released {rec.released_total} + reserved {rec.reserved}",
        )
        snap = ledger.snapshot()
        self.assertEqual(snap.available, snap.cap - snap.reserved - snap.settled)
        self.assertGreaterEqual(snap.available, D("0.00"))


class TestBalances(ReconcileMixin, unittest.TestCase):
    """C1: cap, holds, settled charges and released remainders in Decimal."""

    def test_cap_is_rounded_to_cents_and_stored_as_decimal(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertIsInstance(ledger.cap, Decimal)
        self.assertEqual(ledger.cap, D("10.01"))

    def test_hold_reduces_available_and_increases_reserved(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30.50")
        self.assertEqual(ledger.reserved, D("30.50"))
        self.assertEqual(ledger.available, D("69.50"))
        self.assertEqual(ledger.open_holds(), {"a": D("30.50")})
        self.assertReconciled(ledger)

    def test_settle_below_hold_tracks_settled_and_released_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40")
        released = ledger.settle("a", "15")
        self.assertEqual(released, D("25.00"))
        self.assertEqual(ledger.settled, D("15.00"))
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.available, D("85.00"))
        self.assertEqual(ledger.reconcile().released_total, D("25.00"))
        self.assertReconciled(ledger)

    def test_settle_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40")
        self.assertEqual(ledger.settle("a", "40"), D("0.00"))
        self.assertEqual(ledger.settled, D("40.00"))
        self.assertEqual(ledger.reconcile().released_total, D("0.00"))
        self.assertReconciled(ledger)

    def test_settle_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40")
        released = ledger.settle("a", "55")
        self.assertEqual(released, D("0.00"))
        self.assertEqual(ledger.settled, D("55.00"))
        self.assertEqual(ledger.available, D("45.00"))
        self.assertEqual(ledger.reconcile().excess_total, D("15.00"))
        self.assertReconciled(ledger)

    def test_release_open_hold_refunds_everything(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40")
        self.assertEqual(ledger.release("a"), D("40.00"))
        self.assertEqual(ledger.available, D("100.00"))
        self.assertEqual(ledger.reconcile().released_total, D("40.00"))
        self.assertReconciled(ledger)

    def test_reconcile_after_each_kind_of_step(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("below", "20")
        ledger.reserve("exact", "20")
        ledger.reserve("above", "20")
        ledger.reserve("released", "20")
        ledger.reserve("open", "20")
        self.assertReconciled(ledger)
        ledger.settle("below", "5")
        self.assertReconciled(ledger)
        ledger.settle("exact", "20")
        self.assertReconciled(ledger)
        ledger.settle("above", "27.50")
        self.assertReconciled(ledger)
        ledger.release("released")
        self.assertReconciled(ledger)
        self.assertEqual(ledger.reconcile().holds_total, D("100.00"))
        self.assertEqual(ledger.reconcile().excess_total, D("7.50"))
        self.assertEqual(ledger.reconcile().settled_total, D("52.50"))
        self.assertEqual(ledger.reconcile().released_total, D("35.00"))
        self.assertEqual(ledger.reconcile().reserved, D("20.00"))


class TestRounding(ReconcileMixin, unittest.TestCase):
    """C4: exact half-up cent rounding."""

    def test_half_cent_rounds_up(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005"), D("1.01"))
        self.assertEqual(ledger.reserve("b", "0.125"), D("0.13"))

    def test_below_half_cent_rounds_down(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.004"), D("1.00"))

    def test_rounded_amounts_reconcile_exactly(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.335")  # hold 0.34
        ledger.settle("a", "0.001")  # charge 0.00, release 0.34
        self.assertEqual(ledger.settled, D("0.00"))
        self.assertEqual(ledger.reconcile().released_total, D("0.34"))
        self.assertReconciled(ledger)

    def test_accepts_int_and_str_inputs(self) -> None:
        ledger = WorkflowCostLedger(5)
        self.assertEqual(ledger.reserve("a", 2), D("2.00"))
        self.assertEqual(ledger.reserve("b", "1.5"), D("1.50"))
        self.assertEqual(ledger.available, D("1.50"))

    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("b", True)

    def test_rejects_non_finite_values(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("b", "Infinity")


class TestNegativeAmounts(ReconcileMixin, unittest.TestCase):
    """C2: sign is checked before rounding, so -0.004 cannot slip through."""

    def test_negative_cap_minus_0_004_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-0.004")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-1")

    def test_negative_hold_minus_0_004_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.reserved, D("0.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_minus_0_004_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.open_holds(), {"a": D("5.00")})
        self.assertReconciled(ledger)

    def test_zero_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("0")
        self.assertEqual(ledger.reserve("a", "0"), D("0.00"))
        self.assertEqual(ledger.settle("a", "0.00"), D("0.00"))
        self.assertReconciled(ledger)

    def test_no_negative_zero_in_output(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0")
        self.assertEqual(str(ledger.reserved), "0.00")
        self.assertFalse(ledger.reserved.is_signed())


class TestOverBudget(ReconcileMixin, unittest.TestCase):
    """C2: over-commit past the cap is refused and leaves state untouched."""

    def test_hold_above_available_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(InsufficientBudgetError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.reserved, D("60.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertReconciled(ledger)

    def test_hold_exactly_available_allowed(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciled(ledger)

    def test_excess_above_free_budget_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40")
        ledger.reserve("b", "50")  # available now 10
        with self.assertRaises(InsufficientBudgetError):
            ledger.settle("a", "50.01")  # excess 10.01 > free 10.00
        self.assertEqual(ledger.open_holds(), {"a": D("40.00"), "b": D("50.00")})
        self.assertEqual(ledger.settled, D("0.00"))
        self.assertReconciled(ledger)

    def test_excess_exactly_free_budget_accepted(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40")
        ledger.reserve("b", "50")  # available 10
        ledger.settle("a", "50")  # excess 10 == free 10
        self.assertEqual(ledger.available, D("0.00"))
        self.assertReconciled(ledger)

    def test_cap_never_exceeded_by_mixed_steps(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        with self.assertRaises(InsufficientBudgetError):
            ledger.reserve("c", "0.01")
        self.assertReconciled(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    """C2/C4: duplicate reservations and transitions on unreserved steps."""

    def test_duplicate_open_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "5")
        self.assertEqual(ledger.reserved, D("10.00"))
        self.assertReconciled(ledger)

    def test_reserving_settled_step_again_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_reserving_released_step_again_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.release("a")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "4")
        self.assertEqual(ledger.settled, D("4.00"))
        self.assertReconciled(ledger)

    def test_release_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertReconciled(ledger)

    def test_blank_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("  ", "1")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve(None, "1")  # type: ignore[arg-type]


class TestSnapshotAndAudit(ReconcileMixin, unittest.TestCase):
    """C3: deterministic snapshots and ordered audit entries."""

    def test_snapshot_fields(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30")
        ledger.settle("a", "12.5")
        snap = ledger.snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=D("100.00"),
                reserved=D("0.00"),
                settled=D("12.50"),
                available=D("87.50"),
            ),
        )

    def test_snapshot_is_deterministic_across_identical_runs(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("50")
            ledger.reserve("x", "10.10")
            ledger.reserve("y", "5")
            ledger.settle("x", "11")
            ledger.release("y")
            return ledger.snapshot(), ledger.audit_log

        self.assertEqual(run(), run())

    def test_snapshot_does_not_change_when_later_steps_happen(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        before = ledger.snapshot()
        ledger.reserve("b", "10")
        self.assertEqual(before.reserved, D("10.00"))

    def test_audit_log_is_ordered_and_complete(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "15")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount, D("15.00"))
        self.assertEqual(log[2].excess, D("5.00"))
        self.assertEqual(log[2].released, D("0.00"))

    def test_audit_records_excess_and_release_amounts(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "13")
        ledger.reserve("b", "10")
        ledger.settle("b", "4")
        log = ledger.audit_log
        self.assertEqual(log[1].excess, D("3.00"))
        self.assertEqual(log[3].released, D("6.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        for action in (
            lambda: ledger.reserve("a", "1"),
            lambda: ledger.reserve("b", "100"),
            lambda: ledger.settle("zz", "1"),
            lambda: ledger.settle("a", "-0.004"),
        ):
            with self.assertRaises(DagCostLedgerError):
                action()
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertReconciled(ledger)


if __name__ == "__main__":
    unittest.main()
