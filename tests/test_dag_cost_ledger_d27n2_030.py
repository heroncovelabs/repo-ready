import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_030 import (
    BudgetExceededError,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    UnknownStepError,
    WorkflowCostLedger,
)


def _snap(ledger: WorkflowCostLedger) -> tuple[str, str, str, str]:
    s = ledger.snapshot()
    return (str(s.cap), str(s.reserved), str(s.settled), str(s.available))


class ReconcileMixin:
    """Every step in these tests is followed by a reconciliation check."""

    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds {rec.holds} + excess {rec.excess} != settled {rec.settled} "
            f"+ released {rec.released} + on_hold {rec.on_hold}",
        )


class TestCentRounding(ReconcileMixin, unittest.TestCase):
    def test_cap_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(str(WorkflowCostLedger("10.005").snapshot().cap), "10.01")
        self.assertEqual(str(WorkflowCostLedger("10.004").snapshot().cap), "10.00")

    def test_hold_and_charge_round_half_up(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "1.005")
        self.assertEqual(str(ledger.snapshot().reserved), "1.01")
        ledger.settle("a", "0.995")
        self.assertEqual(str(ledger.snapshot().settled), "1.00")
        self.assertEqual(str(ledger.snapshot().available), "99.00")
        self.assertBalanced(ledger)

    def test_decimal_and_int_inputs_are_exact(self) -> None:
        ledger = WorkflowCostLedger(Decimal("0.30"))
        ledger.reserve("a", 0)
        ledger.reserve("b", Decimal("0.10"))
        ledger.reserve("c", "0.20")
        self.assertEqual(str(ledger.snapshot().reserved), "0.30")
        self.assertEqual(str(ledger.snapshot().available), "0.00")
        self.assertBalanced(ledger)

    def test_result_types_are_decimal(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        snap = ledger.snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.5)
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))

    def test_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)

    def test_non_finite_is_rejected(self) -> None:
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                WorkflowCostLedger(bad)


class TestNegativeSignBeforeRounding(ReconcileMixin, unittest.TestCase):
    """-0.004 rounds to -0.00, which is not below zero, so the sign must be
    checked on the raw value."""

    def test_negative_cap_of_minus_0_004_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-0.004")

    def test_negative_hold_of_minus_0_004_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        before = _snap(ledger)
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(_snap(ledger), before)
        self.assertEqual(ledger.audit_log, ())
        self.assertBalanced(ledger)

    def test_negative_charge_of_minus_0_004_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        before = _snap(ledger)
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.004")
        self.assertEqual(_snap(ledger), before)
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertBalanced(ledger)

    def test_negative_zero_is_accepted_as_zero(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "-0.000")
        snap = ledger.snapshot()
        self.assertEqual(str(snap.reserved), "0.00")
        self.assertEqual(str(snap.available), "10.00")
        self.assertBalanced(ledger)

    def test_plain_negative_amounts_are_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", -1)
        self.assertBalanced(ledger)


class TestSnapshotsAndLog(ReconcileMixin, unittest.TestCase):
    def test_snapshot_fields_after_each_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.reserve("a", "4")
        self.assertEqual(snap.to_dict(), {"cap": "10.00", "reserved": "4.00",
                                          "settled": "0.00", "available": "6.00"})
        snap = ledger.settle("a", "3")
        self.assertEqual(snap.to_dict(), {"cap": "10.00", "reserved": "0.00",
                                          "settled": "3.00", "available": "7.00"})
        self.assertBalanced(ledger)

    def test_audit_log_is_ordered_and_numbered(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "3")
        ledger.settle("a", "1")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"),
                          ("settle", "a"), ("release", "b")])
        self.assertEqual(log[2].refunded, Decimal("1.00"))
        self.assertEqual(log[3].refunded, Decimal("3.00"))
        self.assertEqual(log[0].to_dict()["amount"], "2.00")
        self.assertBalanced(ledger)

    def test_identical_sequences_give_identical_output(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("x", "5.555")
            ledger.settle("x", "7.00")
            ledger.reserve("y", "1")
            ledger.release("y")
            return (_snap(ledger), [e.to_dict() for e in ledger.audit_log])

        self.assertEqual(run(), run())

    def test_failed_operations_leave_no_log_entry(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("zzz", "1")
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertBalanced(ledger)


class TestPartialRefundOnSettle(ReconcileMixin, unittest.TestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "3.25")
        snap = ledger.snapshot()
        self.assertEqual(str(snap.reserved), "0.00")
        self.assertEqual(str(snap.settled), "3.25")
        self.assertEqual(str(snap.available), "6.75")
        self.assertEqual(str(ledger.audit_log[-1].refunded), "1.75")
        rec = ledger.reconcile()
        self.assertEqual(rec.released, Decimal("1.75"))
        self.assertBalanced(ledger)

    def test_refund_is_cent_rounded(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.004")  # charge rounds to 0.00, refund 1.00
        self.assertEqual(str(ledger.snapshot().settled), "0.00")
        self.assertEqual(str(ledger.audit_log[-1].refunded), "1.00")
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.50")
        ledger.settle("a", "2.50")
        self.assertEqual(str(ledger.audit_log[-1].refunded), "0.00")
        self.assertEqual(str(ledger.audit_log[-1].excess), "0.00")
        self.assertEqual(str(ledger.snapshot().available), "7.50")
        self.assertBalanced(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "0")
        self.assertEqual(str(ledger.snapshot().available), "10.00")
        self.assertBalanced(ledger)


class TestChargeAboveHold(ReconcileMixin, unittest.TestCase):
    """Overage is accepted only when the free budget covers it."""

    def test_overage_within_free_budget_is_accepted_and_counted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "1")
        ledger.settle("a", "6")  # overage 2, free budget 5
        snap = ledger.snapshot()
        self.assertEqual(str(snap.reserved), "1.00")
        self.assertEqual(str(snap.settled), "6.00")
        self.assertEqual(str(snap.available), "3.00")
        self.assertEqual(str(ledger.audit_log[-1].excess), "2.00")
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, Decimal("2.00"))
        self.assertBalanced(ledger)

    def test_overage_exactly_covered_by_free_budget_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "10")  # overage 6, free budget 6
        self.assertEqual(str(ledger.snapshot().available), "0.00")
        self.assertBalanced(ledger)

    def test_overage_beyond_free_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "1")
        before = _snap(ledger)
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "9.01")  # overage 5.01, free budget 5.00
        self.assertEqual(_snap(ledger), before)
        self.assertEqual(len(ledger.audit_log), 2)
        self.assertBalanced(ledger)
        # The step stays open, so it can still be settled within budget.
        ledger.settle("a", "5")
        self.assertBalanced(ledger)

    def test_overage_check_uses_cent_rounded_values(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "9.99")
        # 10.004 rounds to 10.00, overage 0.01, free budget 0.01 -> accepted.
        ledger.settle("a", "10.004")
        self.assertEqual(str(ledger.snapshot().settled), "10.00")
        self.assertBalanced(ledger)

    def test_overage_with_zero_free_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "10.01")
        self.assertBalanced(ledger)


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_hold_above_available_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        before = _snap(ledger)
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertEqual(_snap(ledger), before)
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertBalanced(ledger)

    def test_hold_exactly_available_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(str(ledger.snapshot().available), "0.00")
        self.assertBalanced(ledger)

    def test_hold_sums_never_pass_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.33")
        ledger.reserve("b", "0.33")
        ledger.reserve("c", "0.33")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("d", "0.02")
        snap = ledger.snapshot()
        self.assertLessEqual(Decimal(snap.reserved) + Decimal(snap.settled), Decimal(snap.cap))
        self.assertBalanced(ledger)

    def test_hold_after_settlement_uses_settled_spend(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "2")  # 8 refunded
        ledger.reserve("b", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("c", "0.01")
        self.assertBalanced(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        self.assertBalanced(ledger)

    def test_reservation_of_settled_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        self.assertBalanced(ledger)

    def test_reservation_of_released_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        self.assertBalanced(ledger)

    def test_settling_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, ())
        self.assertBalanced(ledger)

    def test_releasing_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")
        self.assertBalanced(ledger)

    def test_settling_twice_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        before = _snap(ledger)
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(_snap(ledger), before)
        self.assertBalanced(ledger)

    def test_settling_released_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertBalanced(ledger)

    def test_releasing_settled_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_releasing_twice_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_blank_step_id_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")
        with self.assertRaises(ValueError):
            ledger.reserve(7, "1")  # type: ignore[arg-type]


class TestReleaseAndReconcile(ReconcileMixin, unittest.TestCase):
    def test_release_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        snap = ledger.release("a")
        self.assertEqual(snap.to_dict(), {"cap": "10.00", "reserved": "0.00",
                                          "settled": "0.00", "available": "10.00"})
        self.assertEqual(str(ledger.audit_log[-1].refunded), "4.50")
        self.assertEqual(ledger.reconcile().released, Decimal("4.50"))
        self.assertBalanced(ledger)

    def test_reconcile_with_every_kind_of_step(self) -> None:
        ledger = WorkflowCostLedger("100")
        self.assertBalanced(ledger)  # empty ledger
        ledger.reserve("below", "10")
        self.assertBalanced(ledger)  # open hold
        ledger.reserve("exact", "20")
        self.assertBalanced(ledger)
        ledger.reserve("over", "15")
        self.assertBalanced(ledger)
        ledger.reserve("freed", "5")
        self.assertBalanced(ledger)

        ledger.settle("below", "4")       # charged below hold
        self.assertBalanced(ledger)
        ledger.settle("exact", "20")      # charged exactly at hold
        self.assertBalanced(ledger)
        ledger.settle("over", "18")       # charged above hold, covered by free budget
        self.assertBalanced(ledger)
        ledger.release("freed")           # released
        self.assertBalanced(ledger)

        rec = ledger.reconcile()
        self.assertEqual(rec.holds, Decimal("50.00"))
        self.assertEqual(rec.excess, Decimal("3.00"))
        self.assertEqual(rec.settled, Decimal("42.00"))
        self.assertEqual(rec.released, Decimal("11.00"))  # 6 below + 0 exact + 0 over + 5 freed
        self.assertEqual(rec.on_hold, Decimal("0.00"))

    def test_reconcile_with_steps_still_open(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        ledger.settle("a", "12")  # overage 2, still open b
        rec = ledger.reconcile()
        self.assertEqual(rec.on_hold, Decimal("10.00"))
        self.assertEqual(rec.holds + rec.excess,
                         rec.settled + rec.released + rec.on_hold)
        self.assertBalanced(ledger)

    def test_reconcile_detects_inconsistent_totals(self) -> None:
        # The balanced flag must actually depend on the totals.
        from repo_ready.dag_cost_ledger_d27n2_030 import Reconciliation
        rec = Reconciliation(holds=Decimal("1.00"), excess=Decimal("0.00"),
                             settled=Decimal("0.00"), released=Decimal("0.00"),
                             on_hold=Decimal("0.00"))
        self.assertFalse(rec.balanced)

    def test_reconcile_after_refused_operations(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        for action in (
            lambda: ledger.reserve("b", "7"),
            lambda: ledger.settle("a", "20"),
            lambda: ledger.settle("nope", "1"),
            lambda: ledger.reserve("a", "1"),
        ):
            with self.assertRaises(LedgerError):
                action()
            self.assertBalanced(ledger)
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.004")
        self.assertBalanced(ledger)
        ledger.settle("a", "5")
        self.assertBalanced(ledger)


if __name__ == "__main__":
    unittest.main()
