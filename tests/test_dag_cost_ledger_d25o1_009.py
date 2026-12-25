import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_009 import (
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    UnknownStepError,
)

D = Decimal


class _LedgerCase(unittest.TestCase):
    def assertBalanced(self, ledger: CostLedger) -> None:
        result = ledger.reconcile()
        self.assertTrue(result.balanced, result)

    def assertSnapshot(self, ledger, cap, reserved, settled, available) -> None:
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D(cap))
        self.assertEqual(snap.reserved, D(reserved))
        self.assertEqual(snap.settled, D(settled))
        self.assertEqual(snap.available, D(available))


class TestBalances(_LedgerCase):
    def test_initial_snapshot_is_all_free(self):
        ledger = CostLedger("10")
        self.assertSnapshot(ledger, "10.00", "0.00", "0.00", "10.00")
        self.assertBalanced(ledger)

    def test_reserve_then_settle_below_hold_releases_remainder(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        self.assertSnapshot(ledger, "10.00", "4.00", "0.00", "6.00")
        ledger.settle("a", "2.50")
        self.assertSnapshot(ledger, "10.00", "0.00", "2.50", "7.50")
        self.assertEqual(ledger.state_of("a"), "settled")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().total_released, D("1.50"))

    def test_settle_exactly_at_hold_releases_nothing(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.00")
        self.assertSnapshot(ledger, "10.00", "0.00", "3.00", "7.00")
        self.assertEqual(ledger.reconcile().total_released, D("0.00"))
        self.assertBalanced(ledger)

    def test_settle_above_hold_accepted_when_free_budget_covers_excess(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "5.25")
        self.assertSnapshot(ledger, "10.00", "0.00", "5.25", "4.75")
        result = ledger.reconcile()
        self.assertEqual(result.total_excess, D("1.25"))
        self.assertEqual(result.total_released, D("0.00"))
        self.assertBalanced(ledger)

    def test_settle_above_hold_refused_when_free_budget_short(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        # free budget after both holds is 1.00; excess 1.01 must be refused
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.state_of("a"), "open")
        self.assertSnapshot(ledger, "10.00", "9.00", "0.00", "1.00")
        self.assertBalanced(ledger)

    def test_settle_above_hold_exact_free_budget_is_accepted(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        ledger.settle("a", "5.00")  # excess 1.00 equals free budget
        self.assertSnapshot(ledger, "10.00", "5.00", "5.00", "0.00")
        self.assertBalanced(ledger)

    def test_release_returns_hold_to_free_budget(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.release("a")
        self.assertSnapshot(ledger, "10.00", "0.00", "0.00", "10.00")
        self.assertEqual(ledger.state_of("a"), "released")
        self.assertEqual(ledger.reconcile().total_released, D("6.00"))
        self.assertBalanced(ledger)

    def test_still_open_hold_reconciles(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.00")
        result = ledger.reconcile()
        self.assertEqual(result.open_holds, D("2.00"))
        self.assertBalanced(ledger)

    def test_multi_step_mixed_reconciles_after_every_step(self):
        ledger = CostLedger("20.00")
        steps = [
            ("reserve", "a", "5.00"),
            ("reserve", "b", "5.00"),
            ("settle", "a", "4.00"),   # below
            ("reserve", "c", "4.00"),
            ("settle", "b", "5.00"),   # exactly at
            ("settle", "c", "6.00"),   # above, excess 2.00 accepted (free budget 7.00)
            ("reserve", "d", "1.00"),
            ("release", "d", None),
        ]
        for action, step, amount in steps:
            if action == "reserve":
                ledger.reserve(step, amount)
            elif action == "settle":
                ledger.settle(step, amount)
            else:
                ledger.release(step)
            self.assertBalanced(ledger)
        self.assertSnapshot(ledger, "20.00", "0.00", "15.00", "5.00")

    def test_exact_decimal_no_float_drift(self):
        ledger = CostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertSnapshot(ledger, "1.00", "1.00", "0.00", "0.00")
        for i in range(10):
            ledger.settle(f"s{i}", "0.10")
        self.assertSnapshot(ledger, "1.00", "0.00", "1.00", "0.00")
        self.assertBalanced(ledger)


class TestCentRounding(_LedgerCase):
    def test_half_up_rounding_of_hold(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.005")  # -> 1.01
        self.assertSnapshot(ledger, "10.00", "1.01", "0.00", "8.99")

    def test_below_half_rounds_down(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.004")  # -> 1.00
        self.assertSnapshot(ledger, "10.00", "1.00", "0.00", "9.00")

    def test_settlement_rounds_to_cents(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.994")  # -> 1.99, released 0.01
        self.assertEqual(ledger.reconcile().total_released, D("0.01"))
        self.assertSnapshot(ledger, "10.00", "0.00", "1.99", "8.01")
        self.assertBalanced(ledger)

    def test_cap_rounds_to_cents(self):
        self.assertSnapshot(CostLedger("9.999"), "10.00", "0.00", "0.00", "10.00")

    def test_accepts_int_and_decimal_inputs(self):
        ledger = CostLedger(10)
        ledger.reserve("a", D("2.5"))
        ledger.reserve("b", 3)
        self.assertSnapshot(ledger, "10.00", "5.50", "0.00", "4.50")

    def test_float_is_rejected(self):
        with self.assertRaises(InvalidAmountError):
            CostLedger(10.0)
        ledger = CostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)

    def test_non_finite_is_rejected(self):
        ledger = CostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "Infinity")


class TestPartialRefunds(_LedgerCase):
    def test_partial_refund_on_settlement_is_released_remainder(self):
        ledger = CostLedger("50.00")
        ledger.reserve("build", "12.34")
        ledger.settle("build", "10.00")
        result = ledger.reconcile()
        self.assertEqual(result.total_released, D("2.34"))
        self.assertEqual(result.total_settled, D("10.00"))
        self.assertSnapshot(ledger, "50.00", "0.00", "10.00", "40.00")
        self.assertBalanced(ledger)

    def test_released_remainder_is_reusable_by_later_step(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "9.00")  # needs the 7.00 refunded from a
        self.assertSnapshot(ledger, "10.00", "9.00", "1.00", "0.00")
        self.assertBalanced(ledger)


class TestOverBudgetRefusal(_LedgerCase):
    def test_reserve_over_cap_refused(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertSnapshot(ledger, "10.00", "7.00", "0.00", "3.00")
        self.assertBalanced(ledger)

    def test_reserve_exactly_cap_accepted(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertSnapshot(ledger, "10.00", "10.00", "0.00", "0.00")

    def test_settled_spend_counts_against_cap(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.settle("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4.00")
        self.assertSnapshot(ledger, "10.00", "4.00", "6.00", "0.00")
        self.assertBalanced(ledger)

    def test_refused_reserve_leaves_no_step_behind(self):
        ledger = CostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        with self.assertRaises(UnknownStepError):
            ledger.state_of("a")
        self.assertEqual(ledger.audit_log, ())


class TestInvalidInputs(_LedgerCase):
    def test_negative_cap_rejected(self):
        with self.assertRaises(InvalidAmountError):
            CostLedger("-1.00")

    def test_negative_hold_rejected(self):
        ledger = CostLedger("10.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_actual_rejected(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.state_of("a"), "open")
        self.assertBalanced(ledger)

    def test_zero_hold_allowed(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "0")
        ledger.settle("a", "0.00")
        self.assertBalanced(ledger)

    def test_empty_step_id_rejected(self):
        ledger = CostLedger("10.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("", "1.00")

    def test_bool_amount_rejected(self):
        ledger = CostLedger("10.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", True)


class TestInvalidTransitions(_LedgerCase):
    def test_duplicate_reservation_rejected(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        self.assertSnapshot(ledger, "10.00", "1.00", "0.00", "9.00")
        self.assertBalanced(ledger)

    def test_reserve_after_settle_is_duplicate(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_rejected(self):
        ledger = CostLedger("10.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_release_unreserved_step_rejected(self):
        ledger = CostLedger("10.00")
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")

    def test_double_settle_rejected(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertSnapshot(ledger, "10.00", "0.00", "1.00", "9.00")
        self.assertBalanced(ledger)

    def test_settle_after_release_rejected(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertBalanced(ledger)

    def test_release_after_settle_rejected(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_release_twice_rejected(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")


class TestAuditLog(_LedgerCase):
    def test_entries_are_ordered_and_sequenced(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "5.00")   # excess 1.00
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount, D("5.00"))
        self.assertEqual(log[2].excess, D("1.00"))
        self.assertEqual(log[2].released, D("0.00"))
        self.assertEqual(log[3].released, D("3.00"))

    def test_refused_operations_are_not_logged(self):
        ledger = CostLedger("10.00")
        ledger.reserve("a", "9.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        self.assertEqual(len(ledger.audit_log), 1)

    def test_identical_sequences_produce_identical_logs_and_snapshots(self):
        def run():
            ledger = CostLedger("7.00")
            ledger.reserve("x", "2.333")
            ledger.reserve("y", "3.00")
            ledger.settle("x", "1.10")
            return ledger.audit_log, ledger.snapshot()

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
