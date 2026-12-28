import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_130 import (
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
    WorkflowCostLedger,
)

D = Decimal


class LedgerTestCase(unittest.TestCase):
    def make(self, cap="100.00") -> WorkflowCostLedger:
        return WorkflowCostLedger(cap)

    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()  # raises LedgerError on mismatch
        self.assertEqual(
            report.total_held_usd,
            report.settled_usd + report.released_usd + report.open_usd,
        )
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, snap.available_usd + snap.reserved_usd + snap.settled_usd)


class TestBalanceAndDecimal(LedgerTestCase):
    def test_initial_snapshot_is_exact_decimal(self):
        snap = self.make("250.5").snapshot()
        self.assertEqual(snap.cap_usd, D("250.50"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("250.50"))
        for value in (snap.cap_usd, snap.reserved_usd, snap.settled_usd, snap.available_usd):
            self.assertIsInstance(value, Decimal)

    def test_float_inputs_are_rejected(self):
        ledger = self.make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("s1", 0.1)
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(10.0)

    def test_bool_and_garbage_inputs_are_rejected(self):
        ledger = self.make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("s1", True)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("s1", "abc")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("s1", "NaN")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("s1", "Infinity")

    def test_snapshot_as_dict_is_deterministic_strings(self):
        ledger = self.make("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap_usd": "10.00", "reserved_usd": "2.50", "settled_usd": "0.00", "available_usd": "7.50"},
        )


class TestCentRounding(LedgerTestCase):
    def test_half_up_rounding_to_cents_on_reserve(self):
        ledger = self.make("100")
        ledger.reserve("a", "1.005")  # -> 1.01 (ROUND_HALF_UP)
        self.assertEqual(ledger.snapshot().reserved_usd, D("1.01"))
        self.assertEqual(ledger.snapshot().available_usd, D("98.99"))
        self.assertReconciles(ledger)

    def test_half_up_rounding_on_settle(self):
        ledger = self.make("100")
        ledger.reserve("a", "10.00")
        remainder = ledger.settle("a", "3.235")  # -> 3.24 settled, 6.76 released
        self.assertEqual(remainder, D("6.76"))
        self.assertEqual(ledger.snapshot().settled_usd, D("3.24"))
        self.assertReconciles(ledger)

    def test_sub_cent_rounding_down(self):
        ledger = self.make("100")
        ledger.reserve("a", "0.004")  # -> 0.00, valid non-negative
        self.assertEqual(ledger.snapshot().reserved_usd, D("0.00"))
        self.assertReconciles(ledger)

    def test_sum_of_rounded_amounts_is_exact(self):
        ledger = self.make("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved_usd, D("1.00"))
        self.assertEqual(ledger.snapshot().available_usd, D("0.00"))
        self.assertReconciles(ledger)


class TestNegativeAmounts(LedgerTestCase):
    def test_negative_cap_rejected(self):
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-1")

    def test_negative_cap_just_below_zero_rejected_before_rounding(self):
        # -0.004 rounds to -0.00 (== 0), so the sign must be checked on the raw value.
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-0.004")
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(D("-0.004"))

    def test_negative_hold_rejected_before_rounding(self):
        ledger = self.make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.004")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", D("-0.004"))
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-5")
        self.assertEqual(ledger.snapshot().reserved_usd, D("0.00"))
        self.assertIsNone(ledger.hold_state("a"))

    def test_negative_charge_rejected_before_rounding(self):
        ledger = self.make()
        ledger.reserve("a", "5.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.004")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", D("-0.004"))
        self.assertEqual(ledger.hold_state("a"), "open")
        self.assertEqual(ledger.snapshot().settled_usd, D("0.00"))
        self.assertReconciles(ledger)

    def test_negative_zero_string_is_not_negative(self):
        ledger = self.make()
        ledger.reserve("a", "-0")  # numerically zero, not below zero
        self.assertEqual(ledger.snapshot().reserved_usd, D("0.00"))
        self.assertReconciles(ledger)


class TestOverBudget(LedgerTestCase):
    def test_hold_exceeding_available_is_refused(self):
        ledger = self.make("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertIsNone(ledger.hold_state("b"))
        self.assertEqual(ledger.snapshot().available_usd, D("3.00"))
        self.assertReconciles(ledger)

    def test_hold_exactly_at_available_is_allowed(self):
        ledger = self.make("10.00")
        ledger.reserve("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available_usd, D("0.00"))
        self.assertReconciles(ledger)

    def test_charge_exactly_at_hold_settles_with_no_remainder(self):
        ledger = self.make("10.00")
        ledger.reserve("a", "4.00")
        remainder = ledger.settle("a", "4.00")
        self.assertEqual(remainder, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled_usd, D("4.00"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("6.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_is_refused_even_with_free_budget(self):
        ledger = self.make("100.00")  # plenty of free budget
        ledger.reserve("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "4.01")
        # Refused: state unchanged, still open, reconciliation still holds.
        self.assertEqual(ledger.hold_state("a"), "open")
        self.assertEqual(ledger.snapshot().settled_usd, D("0.00"))
        self.assertEqual(ledger.snapshot().reserved_usd, D("4.00"))
        self.assertReconciles(ledger)
        # The step can still be settled within its hold.
        self.assertEqual(ledger.settle("a", "4.00"), D("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_by_rounding_is_refused(self):
        ledger = self.make("100.00")
        ledger.reserve("a", "1.00")
        # 1.004 rounds to 1.00 (within hold); 1.005 rounds to 1.01 (above hold).
        self.assertEqual(ledger.settle("a", "1.004"), D("0.00"))
        ledger2 = self.make("100.00")
        ledger2.reserve("a", "1.00")
        with self.assertRaises(OverBudgetError):
            ledger2.settle("a", "1.005")
        self.assertReconciles(ledger2)

    def test_zero_cap_refuses_any_positive_hold(self):
        ledger = self.make("0")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "0.01")
        self.assertReconciles(ledger)


class TestPartialRefundOnSettlement(LedgerTestCase):
    def test_partial_settlement_releases_remainder(self):
        ledger = self.make("20.00")
        ledger.reserve("a", "8.00")
        self.assertEqual(ledger.settle("a", "5.25"), D("2.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled_usd, D("5.25"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("14.75"))
        self.assertReconciles(ledger)

    def test_zero_charge_releases_full_hold(self):
        ledger = self.make("20.00")
        ledger.reserve("a", "8.00")
        self.assertEqual(ledger.settle("a", "0"), D("8.00"))
        self.assertEqual(ledger.snapshot().available_usd, D("20.00"))
        self.assertReconciles(ledger)

    def test_partial_refund_is_logged_as_release(self):
        ledger = self.make("20.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "5.25")
        entries = [(e.action, e.amount_usd) for e in ledger.audit_log()]
        self.assertEqual(entries, [("reserve", D("8.00")), ("settle", D("5.25")), ("release", D("2.75"))])

    def test_released_hold_can_be_reused_budget(self):
        ledger = self.make("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "9.00")  # the 9.00 refund is available again
        self.assertEqual(ledger.snapshot().available_usd, D("0.00"))
        self.assertReconciles(ledger)

    def test_full_release_of_open_hold(self):
        ledger = self.make("10.00")
        ledger.reserve("a", "6.00")
        self.assertEqual(ledger.release("a"), D("6.00"))
        self.assertEqual(ledger.hold_state("a"), "released")
        self.assertEqual(ledger.snapshot().available_usd, D("10.00"))
        self.assertReconciles(ledger)

    def test_still_open_hold_is_counted_in_reconciliation(self):
        ledger = self.make("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.50")
        report = ledger.reconcile()
        self.assertEqual(report.total_held_usd, D("5.00"))
        self.assertEqual(report.settled_usd, D("1.50"))
        self.assertEqual(report.released_usd, D("1.50"))
        self.assertEqual(report.open_usd, D("2.00"))
        self.assertReconciles(ledger)


class TestInvalidTransitions(LedgerTestCase):
    def test_duplicate_reservation_refused(self):
        ledger = self.make()
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved_usd, D("1.00"))
        self.assertReconciles(ledger)

    def test_duplicate_reservation_after_settlement_refused(self):
        ledger = self.make()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertReconciles(ledger)

    def test_settle_unreserved_step_refused(self):
        ledger = self.make()
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log(), [])
        self.assertReconciles(ledger)

    def test_settle_twice_refused(self):
        ledger = self.make()
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled_usd, D("1.00"))
        self.assertReconciles(ledger)

    def test_settle_after_release_refused(self):
        ledger = self.make()
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertReconciles(ledger)

    def test_release_twice_refused(self):
        ledger = self.make()
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_release_unreserved_step_refused(self):
        ledger = self.make()
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")

    def test_empty_step_id_refused(self):
        ledger = self.make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("  ", "1.00")

    def test_all_refusals_are_ledger_errors(self):
        for exc in (
            DuplicateStepError,
            InvalidAmountError,
            InvalidTransitionError,
            OverBudgetError,
            UnknownStepError,
        ):
            self.assertTrue(issubclass(exc, LedgerError))


class TestAuditLog(LedgerTestCase):
    def test_ordered_entries_and_sequence_numbers(self):
        ledger = self.make("50.00")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "5.00")
        ledger.settle("a", "4.00")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount_usd) for e in log],
            [
                ("reserve", "a", D("10.00")),
                ("reserve", "b", D("5.00")),
                ("settle", "a", D("4.00")),
                ("release", "a", D("6.00")),
                ("release", "b", D("5.00")),
            ],
        )

    def test_refused_operations_are_not_logged(self):
        ledger = self.make("5.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "6.00")
        self.assertEqual(ledger.audit_log(), [])

    def test_audit_log_is_a_copy(self):
        ledger = self.make("5.00")
        ledger.reserve("a", "1.00")
        ledger.audit_log().clear()
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_identical_sequences_give_identical_logs(self):
        def run():
            ledger = self.make("30.00")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.1")
            return [(e.seq, e.action, e.step_id, str(e.amount_usd)) for e in ledger.audit_log()]

        self.assertEqual(run(), run())


class TestReconciliationAfterEachStep(LedgerTestCase):
    def test_reconcile_after_every_kind_of_step(self):
        ledger = self.make("20.00")
        self.assertReconciles(ledger)
        ledger.reserve("below", "5.00")
        self.assertReconciles(ledger)
        ledger.reserve("exact", "5.00")
        self.assertReconciles(ledger)
        ledger.reserve("above", "5.00")
        self.assertReconciles(ledger)
        ledger.reserve("released", "2.00")
        self.assertReconciles(ledger)
        ledger.settle("below", "3.00")  # charged below hold
        self.assertReconciles(ledger)
        ledger.settle("exact", "5.00")  # charged exactly at hold
        self.assertReconciles(ledger)
        with self.assertRaises(OverBudgetError):
            ledger.settle("above", "5.01")  # charged above hold: refused
        self.assertReconciles(ledger)
        ledger.release("released")  # released
        self.assertReconciles(ledger)
        # "above" is still open after the refusal.
        report = ledger.reconcile()
        self.assertEqual(report.total_held_usd, D("17.00"))
        self.assertEqual(report.settled_usd, D("8.00"))
        self.assertEqual(report.released_usd, D("4.00"))
        self.assertEqual(report.open_usd, D("5.00"))
        self.assertEqual(ledger.hold_state("above"), "open")


if __name__ == "__main__":
    unittest.main()
