import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_142 import (
    BalanceSnapshot,
    BudgetExceededError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)

D = Decimal


class _ReconcileMixin:
    def assertReconciled(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)
        self.assertEqual(
            rec.total_holds + rec.total_excess,
            rec.total_settled + rec.total_released + rec.open_holds,
        )


class TestCapAndBalances(_ReconcileMixin, unittest.TestCase):
    # C1: cap, holds, settled charges and released remainders as Decimal.
    def test_balances_track_cap_reserved_settled_available(self):
        ledger = WorkflowCostLedger(D("100.00"))
        ledger.reserve("a", D("40.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("100.00"))
        self.assertEqual(snap.reserved, D("40.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("60.00"))
        ledger.settle("a", D("25.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("25.00"))
        self.assertEqual(snap.available, D("75.00"))
        self.assertIsInstance(snap.available, Decimal)

    def test_int_amounts_are_accepted_as_exact_decimal(self):
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", 4)
        self.assertEqual(ledger.snapshot().available, D("6.00"))
        self.assertIsInstance(ledger.cap, Decimal)

    def test_float_amounts_are_rejected(self):
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(D("10"))
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", True)
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))

    # C2: over-committing past workflow_cap_usd is refused.
    def test_hold_that_exceeds_available_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("7.00"))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", D("3.01"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertEqual(ledger.snapshot().available, D("3.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.step("b")

    def test_hold_exactly_equal_to_available_is_allowed(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("10.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciled(ledger)

    def test_over_cap_by_one_cent_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", D("10.01"))

    def test_settlement_excess_beyond_free_budget_is_refused_and_state_unchanged(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("8.00"))
        ledger.reserve("b", D("2.00"))  # free budget now 0
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", D("8.01"))
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.step("a").status, "reserved")
        self.assertReconciled(ledger)


class TestNegativeAndSignChecks(_ReconcileMixin, unittest.TestCase):
    # C2: negative amounts are rejected.
    def test_negative_cap_is_rejected(self):
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(D("-1.00"))

    def test_negative_hold_is_rejected(self):
        ledger = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", D("-1.00"))
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))

    def test_negative_charge_is_rejected(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("5.00"))
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", D("-1.00"))
        self.assertEqual(ledger.step("a").status, "reserved")
        self.assertReconciled(ledger)

    # Sign is checked on the raw value, before rounding to cents.
    def test_minus_0_004_as_cap_is_rejected(self):
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(D("-0.004"))

    def test_minus_0_004_as_hold_is_rejected(self):
        ledger = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", D("-0.004"))
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_minus_0_004_as_charge_is_rejected(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("5.00"))
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", D("-0.004"))
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertEqual(ledger.step("a").status, "reserved")
        self.assertReconciled(ledger)

    def test_minus_zero_cent_is_rejected_by_to_cents(self):
        with self.assertRaises(InvalidAmountError):
            to_cents(D("-0.001"))

    def test_non_finite_amounts_are_rejected(self):
        for bad in (D("NaN"), D("Infinity"), D("-Infinity")):
            with self.assertRaises(InvalidAmountError):
                to_cents(bad)

    def test_negative_zero_is_normalised(self):
        self.assertEqual(to_cents(D("-0.00")), D("0.00"))
        self.assertEqual(str(to_cents(D("-0.00"))), "0.00")


class TestExactCentRounding(_ReconcileMixin, unittest.TestCase):
    # C4: exact cent rounding.
    def test_hold_rounds_half_up_to_cents(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("1.005"))
        self.assertEqual(ledger.step("a").hold, D("1.01"))

    def test_hold_below_half_cent_rounds_down(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("1.004"))
        self.assertEqual(ledger.step("a").hold, D("1.00"))

    def test_charge_rounds_half_up_to_cents(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("5.00"))
        ledger.settle("a", D("2.675"))
        self.assertEqual(ledger.step("a").charged, D("2.68"))
        self.assertEqual(ledger.snapshot().settled, D("2.68"))
        self.assertEqual(ledger.snapshot().available, D("7.32"))
        self.assertReconciled(ledger)

    def test_cap_rounds_to_cents(self):
        ledger = WorkflowCostLedger(D("0.005"))
        self.assertEqual(ledger.cap, D("0.01"))

    def test_zero_cap_rounding_to_zero_is_allowed(self):
        ledger = WorkflowCostLedger(D("0.004"))
        self.assertEqual(ledger.cap, D("0.00"))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", D("0.01"))
        ledger.reserve("zero", D("0"))
        self.assertReconciled(ledger)

    def test_rounding_is_not_applied_before_the_budget_check(self):
        # 10.004 rounds to 10.00 and fits; 10.006 rounds to 10.01 and does not.
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("ok", D("10.004"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        ledger2 = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(BudgetExceededError):
            ledger2.reserve("no", D("10.006"))


class TestPartialRefundsAndReconciliation(_ReconcileMixin, unittest.TestCase):
    # C4: partial refunds on settlement.
    def test_charge_below_hold_refunds_remainder(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("6.00"))
        snap = ledger.settle("a", D("4.25"))
        rec = ledger.step("a")
        self.assertEqual(rec.released, D("1.75"))
        self.assertEqual(rec.excess, D("0.00"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("4.25"))
        self.assertEqual(snap.available, D("5.75"))
        self.assertReconciled(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("6.00"))
        ledger.settle("a", D("6.00"))
        rec = ledger.step("a")
        self.assertEqual(rec.released, D("0.00"))
        self.assertEqual(rec.excess, D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("4.00"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_is_accepted_when_free_budget_covers_excess(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("4.00"))
        snap = ledger.settle("a", D("5.50"))
        rec = ledger.step("a")
        self.assertEqual(rec.charged, D("5.50"))
        self.assertEqual(rec.released, D("0.00"))
        self.assertEqual(rec.excess, D("1.50"))
        self.assertEqual(snap.settled, D("5.50"))
        self.assertEqual(snap.available, D("4.50"))
        self.assertReconciled(ledger)

    def test_charge_above_hold_reconciles_with_excess_counted(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("4.00"))
        ledger.settle("a", D("5.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.total_holds, D("4.00"))
        self.assertEqual(rec.total_excess, D("1.50"))
        self.assertEqual(rec.total_settled, D("5.50"))
        self.assertEqual(rec.total_released, D("0.00"))
        self.assertEqual(rec.open_holds, D("0.00"))
        self.assertTrue(rec.balanced)

    def test_reconcile_after_each_kind_of_step(self):
        ledger = WorkflowCostLedger(D("100.00"))
        self.assertReconciled(ledger)  # empty
        ledger.reserve("below", D("10.00"))
        self.assertReconciled(ledger)  # still open
        ledger.reserve("exact", D("10.00"))
        self.assertReconciled(ledger)
        ledger.reserve("above", D("10.00"))
        self.assertReconciled(ledger)
        ledger.reserve("released", D("10.00"))
        self.assertReconciled(ledger)
        ledger.settle("below", D("3.33"))  # charged below hold
        self.assertReconciled(ledger)
        ledger.settle("exact", D("10.00"))  # charged exactly at hold
        self.assertReconciled(ledger)
        ledger.settle("above", D("12.25"))  # charged above hold
        self.assertReconciled(ledger)
        ledger.release("released")  # released
        self.assertReconciled(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.total_holds + rec.total_excess, D("42.25"))
        self.assertEqual(rec.total_settled, D("25.58"))
        self.assertEqual(rec.total_released, D("6.67") + D("10.00"))
        self.assertEqual(rec.open_holds, D("0.00"))

    def test_release_returns_whole_hold(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("7.00"))
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("10.00"))
        self.assertEqual(ledger.step("a").released, D("7.00"))
        self.assertReconciled(ledger)

    def test_open_hold_is_counted_in_reconciliation(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("3.00"))
        ledger.reserve("b", D("2.00"))
        ledger.settle("a", D("1.00"))
        rec = ledger.reconcile()
        self.assertEqual(rec.open_holds, D("2.00"))
        self.assertEqual(rec.total_released, D("2.00"))
        self.assertReconciled(ledger)

    def test_reconcile_detects_drift_between_steps_and_balances(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("3.00"))
        ledger._reserved = D("0.00")  # simulate corrupted internal state
        self.assertFalse(ledger.reconcile().balanced)


class TestInvalidTransitions(_ReconcileMixin, unittest.TestCase):
    # C2 / C4: invalid transitions.
    def test_duplicate_reservation_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("1.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", D("1.00"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_duplicate_reservation_after_settlement_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("1.00"))
        ledger.settle("a", D("1.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", D("1.00"))

    def test_settling_unreserved_step_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", D("1.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_settling_twice_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("2.00"))
        ledger.settle("a", D("1.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1.00"))
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertReconciled(ledger)

    def test_settling_after_release_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("2.00"))
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1.00"))
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertReconciled(ledger)

    def test_releasing_twice_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("2.00"))
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertEqual(ledger.snapshot().available, D("10.00"))

    def test_releasing_unknown_step_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_releasing_settled_step_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("2.00"))
        ledger.settle("a", D("2.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_empty_step_id_is_refused(self):
        ledger = WorkflowCostLedger(D("10.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("", D("1.00"))
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve(None, D("1.00"))  # type: ignore[arg-type]

    def test_all_refusals_are_ledger_errors(self):
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestSnapshotsAndAuditLog(_ReconcileMixin, unittest.TestCase):
    # C3: deterministic balance snapshots.
    def test_snapshot_as_dict_is_deterministic_strings(self):
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("a", D("2.5"))
        d = ledger.snapshot().as_dict()
        self.assertEqual(
            d,
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )
        self.assertEqual(ledger.snapshot(), ledger.snapshot())
        self.assertIsInstance(ledger.snapshot(), BalanceSnapshot)

    def test_same_operations_give_identical_snapshots_and_logs(self):
        def run():
            ledger = WorkflowCostLedger(D("50.00"))
            ledger.reserve("a", D("10.00"))
            ledger.reserve("b", D("5.00"))
            ledger.settle("a", D("8.00"))
            ledger.release("b")
            return ledger

        one, two = run(), run()
        self.assertEqual(one.audit_log, two.audit_log)
        self.assertEqual(one.snapshot(), two.snapshot())

    # C3: ordered audit log entries.
    def test_audit_log_is_ordered_with_sequence_numbers(self):
        ledger = WorkflowCostLedger(D("50.00"))
        ledger.reserve("a", D("10.00"))
        ledger.reserve("b", D("5.00"))
        ledger.settle("a", D("12.00"))
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])

    def test_audit_entries_carry_balances_after_each_step(self):
        ledger = WorkflowCostLedger(D("20.00"))
        ledger.reserve("a", D("10.00"))
        ledger.settle("a", D("4.00"))
        first, second = ledger.audit_log
        self.assertEqual(first.snapshot.reserved, D("10.00"))
        self.assertEqual(first.snapshot.available, D("10.00"))
        self.assertEqual(second.released, D("6.00"))
        self.assertEqual(second.excess, D("0.00"))
        self.assertEqual(second.snapshot.reserved, D("0.00"))
        self.assertEqual(second.snapshot.settled, D("4.00"))
        self.assertEqual(second.snapshot.available, D("16.00"))

    def test_refused_operations_are_not_logged(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("9.00"))
        for call in (
            lambda: ledger.reserve("b", D("2.00")),
            lambda: ledger.reserve("a", D("1.00")),
            lambda: ledger.settle("zzz", D("1.00")),
            lambda: ledger.reserve("c", D("-0.004")),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(len(ledger.audit_log), 1)

    def test_audit_log_is_immutable_tuple(self):
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("1.00"))
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
