import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_079 import (
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
)


class _LedgerCase(unittest.TestCase):
    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        result = ledger.reconcile()
        self.assertTrue(result.balanced)
        self.assertEqual(
            result.holds + result.excess,
            result.settled + result.released + result.still_on_hold,
        )


class TestBalances(_LedgerCase):
    def test_snapshot_tracks_reserved_settled_and_available(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        snap = ledger.reserve("a", "40.00")
        self.assertEqual(snap, BalanceSnapshot(Decimal("100.00"), Decimal("40.00"), Decimal("0.00"), Decimal("60.00")))
        snap = ledger.settle("a", "25.00")
        self.assertEqual(snap, BalanceSnapshot(Decimal("100.00"), Decimal("0.00"), Decimal("25.00"), Decimal("75.00")))

    def test_snapshot_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", "3")
        self.assertEqual(ledger.snapshot(), ledger.snapshot())
        self.assertIsInstance(ledger.snapshot().available, Decimal)

    def test_accepts_int_and_str_and_decimal(self) -> None:
        ledger = WorkflowCostLedger(Decimal("5"))
        self.assertEqual(ledger.cap, Decimal("5.00"))
        ledger.reserve("a", 2)
        ledger.reserve("b", "1.5")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.50"))


class TestExactCentRounding(_LedgerCase):
    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10.005")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.01"))

    def test_hold_below_half_cent_rounds_down(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10.004")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.995")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("99.00"))

    def test_cap_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(WorkflowCostLedger("0.005").cap, Decimal("0.01"))

    def test_totals_are_exact_decimal_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertIsInstance(ledger.snapshot().reserved, Decimal)


class TestSignChecksBeforeRounding(_LedgerCase):
    def test_negative_cap_of_minus_0_004_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-0.004")

    def test_negative_hold_of_minus_0_004_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))
        self.assertEqual(ledger.audit_log()[-1].event, "cap")

    def test_negative_charge_of_minus_0_004_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.004")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_negative_whole_amounts_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger(-1)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(ValueError):
            ledger.reserve("a", -1)
        ledger.reserve("b", 1)
        with self.assertRaises(ValueError):
            ledger.settle("b", "-1.00")

    def test_negative_zero_is_accepted_as_zero(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", Decimal("-0"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))

    def test_non_finite_and_floats_are_refused(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("NaN")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(ValueError):
            ledger.reserve("a", "not-a-number")


class TestPartialRefundOnSettlement(_LedgerCase):
    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "7.25")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("7.25"))
        self.assertEqual(snap.available, Decimal("92.75"))
        self.assertEqual(ledger.reconcile().released, Decimal("2.75"))
        self.assertEqual(ledger.reconcile().excess, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("4.00"))
        self.assertReconciles(ledger)

    def test_refund_of_remainder_frees_budget_for_next_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)


class TestChargeAtHold(_LedgerCase):
    def test_charge_exactly_at_hold_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        result = ledger.reconcile()
        self.assertEqual(result.excess, Decimal("0.00"))
        self.assertEqual(result.released, Decimal("0.00"))
        self.assertEqual(result.settled, Decimal("4.00"))
        self.assertEqual(result.still_on_hold, Decimal("0.00"))
        self.assertReconciles(ledger)


class TestChargeAboveHold(_LedgerCase):
    def test_excess_accepted_when_free_budget_covers_it(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        snap = ledger.settle("a", "6.00")
        self.assertEqual(snap.settled, Decimal("6.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("4.00"))
        result = ledger.reconcile()
        self.assertEqual(result.excess, Decimal("2.00"))
        self.assertEqual(result.holds + result.excess, Decimal("6.00"))
        self.assertReconciles(ledger)

    def test_excess_equal_to_free_budget_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        # free budget after both holds is 3.00
        ledger.settle("a", "7.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_excess_beyond_free_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "7.01")
        # step stays open and nothing moved
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_excess_is_checked_after_cent_rounding(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        # free budget is 3.00; charge 7.004 rounds to 7.00, so excess 3.00 fits exactly
        ledger.settle("a", "7.004")
        self.assertEqual(ledger.reconcile().excess, Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_charge_rounding_up_past_free_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        # 7.005 rounds half-up to 7.01, excess 3.01 is more than the free 3.00
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "7.005")
        self.assertReconciles(ledger)


class TestReconcileAfterEachStepKind(_LedgerCase):
    def test_reconciles_through_mixed_steps(self) -> None:
        ledger = WorkflowCostLedger("20")
        self.assertReconciles(ledger)  # nothing yet
        ledger.reserve("below", "5.00")
        self.assertReconciles(ledger)  # open
        ledger.reserve("at", "4.00")
        self.assertReconciles(ledger)  # open
        ledger.reserve("above", "3.00")
        self.assertReconciles(ledger)  # open
        ledger.reserve("released", "2.00")
        self.assertReconciles(ledger)  # open
        ledger.settle("below", "3.50")
        self.assertReconciles(ledger)  # charged below
        ledger.settle("at", "4.00")
        self.assertReconciles(ledger)  # charged at
        ledger.settle("above", "4.50")
        self.assertReconciles(ledger)  # charged above
        ledger.release("released")
        self.assertReconciles(ledger)  # released
        result = ledger.reconcile()
        self.assertEqual(result.holds, Decimal("14.00"))
        self.assertEqual(result.excess, Decimal("1.50"))
        self.assertEqual(result.settled, Decimal("12.00"))
        self.assertEqual(result.released, Decimal("3.50"))
        self.assertEqual(result.still_on_hold, Decimal("0.00"))

    def test_reconciles_with_step_still_open(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "2")
        ledger.reserve("b", "3")
        result = ledger.reconcile()
        self.assertEqual(result.still_on_hold, Decimal("3.00"))
        self.assertEqual(result.holds, Decimal("9.00"))
        self.assertReconciles(ledger)

    def test_reconciles_after_release_only(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.release("a")
        self.assertEqual(ledger.reconcile().released, Decimal("6.00"))
        self.assertReconciles(ledger)

    def test_reconciles_after_excess_then_open_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "2.50")
        ledger.reserve("b", "5")
        result = ledger.reconcile()
        self.assertEqual(result.excess, Decimal("1.50"))
        self.assertEqual(result.still_on_hold, Decimal("5.00"))
        self.assertReconciles(ledger)


class TestOverBudgetRefusal(_LedgerCase):
    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertReconciles(ledger)

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.01")

    def test_over_budget_is_a_ledger_error(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestInvalidTransitions(_LedgerCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_duplicate_reservation_after_settlement_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_releasing_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_double_settlement_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))
        self.assertReconciles(ledger)

    def test_settle_after_release_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_double_release_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_after_settlement_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_empty_step_id_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("", "1")


class TestAuditLog(_LedgerCase):
    def test_entries_are_ordered_and_sequenced(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "5")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual([e.event for e in log], ["cap", "reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], [None, "a", "b", "a", "b"])
        self.assertEqual(log[3].amount, Decimal("5.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "100")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("zzz", "1")
        self.assertEqual(len(ledger.audit_log()), 2)

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        ledger.reserve("a", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log()), 2)


if __name__ == "__main__":
    unittest.main()
