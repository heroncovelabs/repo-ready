import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_053 import (
    BudgetExceededError,
    CostLedger,
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    ReconciliationError,
    to_cents,
)

D = Decimal


class ReconcileMixin:
    def assertReconciled(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)
        self.assertEqual(ledger.assert_reconciled(), rec)


class TestCentRounding(unittest.TestCase):
    def test_half_up_rounding_to_cents(self) -> None:
        self.assertEqual(to_cents(D("0.005")), D("0.01"))
        self.assertEqual(to_cents(D("0.004")), D("0.00"))
        self.assertEqual(to_cents(D("1.235")), D("1.24"))
        self.assertEqual(to_cents(D("2.675")), D("2.68"))

    def test_int_accepted_and_quantized(self) -> None:
        self.assertEqual(to_cents(7), D("7.00"))

    def test_ledger_rounds_cap_and_holds(self) -> None:
        ledger = CostLedger(D("10.005"))
        self.assertEqual(ledger.cap, D("10.01"))
        ledger.reserve("a", D("0.125"))
        self.assertEqual(ledger.reserved, D("0.13"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(0.1)

    def test_string_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents("1.00")

    def test_bool_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(True)

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(D("NaN"))
        with self.assertRaises(InvalidAmountError):
            to_cents(D("Infinity"))

    def test_negative_rejected_before_rounding(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(D("-0.001"))

    def test_float_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            CostLedger(10.0)  # type: ignore[arg-type]

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            CostLedger(D("-1"))


class TestBalanceAndSnapshot(ReconcileMixin, unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger(D("100"))
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap": "100.00", "reserved": "0.00",
            "settled": "0.00", "available": "100.00",
        })
        self.assertReconciled(ledger)

    def test_reserve_reduces_available(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("a", D("30.10"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("30.10"))
        self.assertEqual(snap.available, D("69.90"))
        self.assertReconciled(ledger)

    def test_charged_below_hold_releases_remainder(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("a", D("10.00"))
        entries = ledger.settle("a", D("4.25"))
        self.assertEqual([e.action for e in entries], ["settle", "release"])
        self.assertEqual(entries[1].amount, D("5.75"))
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (D("0.00"), D("4.25"), D("95.75")))
        self.assertReconciled(ledger)

    def test_charged_exactly_at_hold(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("a", D("10.00"))
        entries = ledger.settle("a", D("10.00"))
        self.assertEqual([e.action for e in entries], ["settle"])
        self.assertEqual(ledger.snapshot().available, D("90.00"))
        self.assertReconciled(ledger)

    def test_charged_above_hold_within_free_budget_is_accepted(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("a", D("10.00"))
        entries = ledger.settle("a", D("12.50"))
        self.assertEqual([e.action for e in entries], ["settle", "overrun"])
        self.assertEqual(entries[1].amount, D("2.50"))
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (D("0.00"), D("12.50"), D("87.50")))
        rec = ledger.reconcile()
        self.assertEqual((rec.holds, rec.overrun, rec.settled, rec.released,
                          rec.open_holds),
                         (D("10.00"), D("2.50"), D("12.50"), D("0.00"), D("0.00")))
        self.assertReconciled(ledger)

    def test_overrun_exactly_equal_to_free_budget_is_accepted(self) -> None:
        ledger = CostLedger(D("20"))
        ledger.reserve("a", D("10"))
        ledger.reserve("b", D("5"))  # free budget is now 5
        ledger.settle("a", D("15"))  # overrun of exactly 5
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciled(ledger)

    def test_reconciles_with_open_steps_after_every_kind(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("below", D("10"))
        self.assertReconciled(ledger)
        ledger.reserve("exact", D("20"))
        self.assertReconciled(ledger)
        ledger.reserve("above", D("30"))
        self.assertReconciled(ledger)
        ledger.settle("below", D("3"))
        self.assertReconciled(ledger)
        ledger.settle("exact", D("20"))
        self.assertReconciled(ledger)
        ledger.settle("above", D("35"))
        self.assertReconciled(ledger)
        ledger.reserve("still-open", D("15"))
        rec = ledger.reconcile()
        self.assertEqual(rec.open_holds, D("15.00"))
        self.assertEqual(rec.released, D("7.00"))
        self.assertEqual(rec.overrun, D("5.00"))
        self.assertReconciled(ledger)

    def test_assert_reconciled_raises_when_unbalanced(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("a", D("10"))
        ledger._holds_total += D("1.00")  # simulate corrupted totals
        with self.assertRaises(ReconciliationError):
            ledger.assert_reconciled()
        self.assertFalse(ledger.reconcile().balanced)


class TestPartialRefunds(ReconcileMixin, unittest.TestCase):
    def test_partial_refund_amount_in_audit(self) -> None:
        ledger = CostLedger(D("50"))
        ledger.reserve("a", D("8.33"))
        entries = ledger.settle("a", D("3.00"))
        self.assertEqual(entries[1].action, "release")
        self.assertEqual(entries[1].amount, D("5.33"))
        self.assertReconciled(ledger)

    def test_full_refund_when_charge_is_zero(self) -> None:
        ledger = CostLedger(D("50"))
        ledger.reserve("a", D("8"))
        entries = ledger.settle("a", D("0"))
        self.assertEqual(entries[1].amount, D("8.00"))
        self.assertEqual(ledger.snapshot().available, D("50.00"))
        self.assertReconciled(ledger)


class TestOverBudgetRefusal(ReconcileMixin, unittest.TestCase):
    def test_hold_above_available_refused(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("7"))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", D("3.01"))
        self.assertEqual(ledger.step_state("b"), "unreserved")
        self.assertReconciled(ledger)

    def test_hold_exactly_available_accepted(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("7"))
        ledger.reserve("b", D("3"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciled(ledger)

    def test_overrun_above_free_budget_refused(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("6"))
        ledger.reserve("b", D("3"))  # free = 1
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", D("7.01"))  # overrun 1.01 > free 1.00
        # refused settle leaves the step open and the books untouched
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertReconciled(ledger)

    def test_overrun_equal_to_one_cent_above_free_refused(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("10"))
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", D("10.01"))
        self.assertReconciled(ledger)

    def test_refused_overrun_can_still_be_settled_within_budget(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("6"))
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", D("10.01"))
        ledger.settle("a", D("10"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciled(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_negative_hold_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", D("-1"))
        self.assertReconciled(ledger)

    def test_negative_actual_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("1"))
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", D("-0.01"))
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertReconciled(ledger)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("1"))
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1"))
        self.assertEqual(ledger.reserved, D("1.00"))
        self.assertReconciled(ledger)

    def test_reserving_settled_step_again_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("1"))
        ledger.settle("a", D("1"))
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1"))
        self.assertReconciled(ledger)

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", D("1"))
        self.assertEqual(ledger.audit_log[-1].action, "open")
        self.assertReconciled(ledger)

    def test_double_settlement_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("2"))
        ledger.settle("a", D("1"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1"))
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertReconciled(ledger)

    def test_empty_step_id_rejected(self) -> None:
        ledger = CostLedger(D("10"))
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("", D("1"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle(None, D("1"))  # type: ignore[arg-type]


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[dict]:
            ledger = CostLedger(D("100"))
            ledger.reserve("a", D("10"))
            ledger.reserve("b", D("5"))
            ledger.settle("a", D("12"))
            ledger.settle("b", D("1"))
            return [e.as_dict() for e in ledger.audit_log]

        first = run()
        self.assertEqual(first, run())
        self.assertEqual([e["seq"] for e in first], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(
            [e["action"] for e in first],
            ["open", "reserve", "reserve", "settle", "overrun", "settle", "release"],
        )

    def test_entry_snapshots_reflect_state_after_action(self) -> None:
        ledger = CostLedger(D("100"))
        ledger.reserve("a", D("10"))
        ledger.settle("a", D("4"))
        log = ledger.audit_log
        self.assertEqual(log[1].snapshot.as_dict(), {
            "cap": "100.00", "reserved": "10.00",
            "settled": "0.00", "available": "90.00",
        })
        self.assertEqual(log[-1].snapshot.as_dict(), {
            "cap": "100.00", "reserved": "0.00",
            "settled": "4.00", "available": "96.00",
        })

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = CostLedger(D("5"))
        before = len(ledger.audit_log)
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", D("6"))
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("b", D("-1"))
        self.assertEqual(len(ledger.audit_log), before)

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = CostLedger(D("5"))
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
