import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_053 import (
    BudgetExceededError,
    LedgerError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class LedgerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger(D("100.00"))

    def assertReconciled(self) -> None:
        self.assertTrue(self.ledger.reconcile().balanced)


class TestConstruction(LedgerTestCase):
    def test_initial_snapshot(self) -> None:
        snap = self.ledger.snapshot()
        self.assertEqual(snap.cap, D("100.00"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("100.00"))

    def test_int_cap_is_quantized(self) -> None:
        ledger = WorkflowCostLedger(50)
        self.assertEqual(ledger.snapshot().available, D("50.00"))

    def test_float_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.5)  # type: ignore[arg-type]

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("-1.00"))

    def test_non_finite_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(D("NaN"))


class TestExactCentRounding(LedgerTestCase):
    def test_hold_rounds_half_up_to_cent(self) -> None:
        self.ledger.reserve("a", D("1.005"))
        self.assertEqual(self.ledger.snapshot().reserved, D("1.01"))

    def test_half_cent_below_rounds_down(self) -> None:
        self.ledger.reserve("a", D("1.004"))
        self.assertEqual(self.ledger.snapshot().reserved, D("1.00"))

    def test_sum_of_thirds_is_exact(self) -> None:
        for i, amount in enumerate(["0.10", "0.20"]):
            self.ledger.reserve(f"s{i}", D(amount))
        self.assertEqual(self.ledger.snapshot().reserved, D("0.30"))
        self.assertEqual(self.ledger.snapshot().available, D("99.70"))

    def test_charge_rounds_half_up(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        self.ledger.settle("a", D("9.995"))
        self.assertEqual(self.ledger.snapshot().settled, D("10.00"))
        self.assertEqual(self.ledger.snapshot().released, D("0.00"))
        self.assertReconciled()

    def test_float_amount_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", 0.1)  # type: ignore[arg-type]

    def test_string_amount_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")  # type: ignore[arg-type]

    def test_bool_amount_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", True)  # type: ignore[arg-type]

    def test_nan_amount_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", D("NaN"))

    def test_infinite_charge_rejected(self) -> None:
        self.ledger.reserve("a", D("1.00"))
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", D("Infinity"))
        self.assertEqual(self.ledger.step_state("a"), "open")


class TestPartialRefundOnSettlement(LedgerTestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        entry = self.ledger.settle("a", D("7.25"))
        self.assertEqual(entry.released, D("2.75"))
        self.assertEqual(entry.excess, D("0.00"))
        snap = self.ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("7.25"))
        self.assertEqual(snap.released, D("2.75"))
        self.assertEqual(snap.available, D("92.75"))
        self.assertReconciled()

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        entry = self.ledger.settle("a", D("10.00"))
        self.assertEqual(entry.released, D("0.00"))
        self.assertEqual(self.ledger.snapshot().available, D("90.00"))
        self.assertReconciled()

    def test_zero_charge_refunds_full_hold(self) -> None:
        self.ledger.reserve("a", D("4.00"))
        self.ledger.settle("a", D("0"))
        snap = self.ledger.snapshot()
        self.assertEqual(snap.released, D("4.00"))
        self.assertEqual(snap.available, D("100.00"))
        self.assertReconciled()

    def test_release_whole_hold(self) -> None:
        self.ledger.reserve("a", D("8.00"))
        entry = self.ledger.release("a")
        self.assertEqual(entry.released, D("8.00"))
        self.assertEqual(self.ledger.snapshot().available, D("100.00"))
        self.assertEqual(self.ledger.step_state("a"), "released")
        self.assertReconciled()

    def test_still_open_reconciles(self) -> None:
        self.ledger.reserve("a", D("30.00"))
        self.ledger.reserve("b", D("20.00"))
        self.ledger.settle("a", D("12.00"))
        snap = self.ledger.snapshot()
        self.assertEqual(snap.reserved, D("20.00"))
        self.assertEqual(snap.available, D("68.00"))
        self.assertReconciled()


class TestOverBudget(LedgerTestCase):
    def test_hold_over_cap_refused(self) -> None:
        with self.assertRaises(BudgetExceededError):
            self.ledger.reserve("a", D("100.01"))
        self.assertIsNone(self.ledger.step_state("a"))
        self.assertEqual(self.ledger.audit_log, [])

    def test_holds_cannot_overcommit_cap(self) -> None:
        self.ledger.reserve("a", D("60.00"))
        with self.assertRaises(BudgetExceededError):
            self.ledger.reserve("b", D("40.01"))
        self.ledger.reserve("b", D("40.00"))
        self.assertEqual(self.ledger.snapshot().available, D("0.00"))
        self.assertReconciled()

    def test_charge_above_hold_refused_when_budget_insufficient(self) -> None:
        self.ledger.reserve("a", D("50.00"))
        self.ledger.reserve("b", D("49.00"))  # available now 1.00
        with self.assertRaises(BudgetExceededError):
            self.ledger.settle("a", D("51.01"))  # excess 1.01 > free 1.00
        self.assertEqual(self.ledger.step_state("a"), "open")
        self.assertEqual(self.ledger.snapshot().available, D("1.00"))
        self.assertReconciled()

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        self.ledger.reserve("a", D("50.00"))
        self.ledger.reserve("b", D("40.00"))  # available 10.00
        entry = self.ledger.settle("a", D("57.50"))  # excess 7.50
        self.assertEqual(entry.excess, D("7.50"))
        self.assertEqual(entry.released, D("0.00"))
        snap = self.ledger.snapshot()
        self.assertEqual(snap.settled, D("57.50"))
        self.assertEqual(snap.excess, D("7.50"))
        self.assertEqual(snap.reserved, D("40.00"))
        self.assertEqual(snap.available, D("2.50"))
        self.assertReconciled()

    def test_charge_above_hold_exactly_consuming_free_budget(self) -> None:
        self.ledger.reserve("a", D("50.00"))
        self.ledger.reserve("b", D("40.00"))
        self.ledger.settle("a", D("60.00"))  # excess 10.00 == free budget
        self.assertEqual(self.ledger.snapshot().available, D("0.00"))
        self.assertReconciled()

    def test_reserve_after_excess_respects_cap(self) -> None:
        self.ledger.reserve("a", D("50.00"))
        self.ledger.settle("a", D("55.00"))
        with self.assertRaises(BudgetExceededError):
            self.ledger.reserve("b", D("45.01"))
        self.ledger.reserve("b", D("45.00"))
        self.assertReconciled()

    def test_negative_available_never_reached(self) -> None:
        self.ledger.reserve("a", D("100.00"))
        with self.assertRaises(BudgetExceededError):
            self.ledger.settle("a", D("100.01"))
        self.assertEqual(self.ledger.snapshot().available, D("0.00"))
        self.assertReconciled()


class TestInvalidInputs(LedgerTestCase):
    def test_negative_hold_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", D("-0.01"))

    def test_negative_charge_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", D("-1.00"))
        self.assertEqual(self.ledger.step_state("a"), "open")

    def test_negative_rounding_to_zero_is_allowed(self) -> None:
        # -0.004 rounds to -0.00, which is zero, not negative.
        self.ledger.reserve("a", D("-0.004"))
        self.assertEqual(self.ledger.snapshot().reserved, D("0.00"))

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("  ", D("1.00"))

    def test_non_string_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve(7, D("1.00"))  # type: ignore[arg-type]


class TestInvalidTransitions(LedgerTestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", D("1.00"))
        self.assertEqual(self.ledger.snapshot().reserved, D("5.00"))

    def test_duplicate_reservation_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        self.ledger.settle("a", D("5.00"))
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", D("1.00"))

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", D("1.00"))
        self.assertEqual(self.ledger.audit_log, [])

    def test_release_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settle_twice_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        self.ledger.settle("a", D("4.00"))
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", D("4.00"))
        self.assertReconciled()

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", D("1.00"))

    def test_release_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        self.ledger.settle("a", D("1.00"))
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.assertReconciled()

    def test_release_twice_rejected(self) -> None:
        self.ledger.reserve("a", D("5.00"))
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")


class TestAuditLogAndSnapshots(LedgerTestCase):
    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        self.ledger.reserve("b", D("20.00"))
        self.ledger.settle("a", D("12.00"))
        self.ledger.release("b")
        log = self.ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].balances.available, D("68.00"))
        self.assertEqual(log[3].balances.available, D("88.00"))

    def test_identical_sequences_produce_identical_logs(self) -> None:
        other = WorkflowCostLedger(D("100.00"))
        for ledger in (self.ledger, other):
            ledger.reserve("a", D("10.00"))
            ledger.settle("a", D("10.50"))
        self.assertEqual(self.ledger.audit_log, other.audit_log)

    def test_refused_operation_not_logged(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", D("1.00"))
        self.assertEqual(len(self.ledger.audit_log), 1)

    def test_snapshot_as_dict_is_strings(self) -> None:
        self.ledger.reserve("a", D("1.5"))
        self.assertEqual(
            self.ledger.snapshot().as_dict(),
            {
                "cap": "100.00",
                "reserved": "1.50",
                "settled": "0.00",
                "available": "98.50",
                "excess": "0.00",
                "released": "0.00",
            },
        )

    def test_audit_log_snapshot_is_frozen_in_time(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        first = self.ledger.audit_log[0]
        self.ledger.settle("a", D("2.00"))
        self.assertEqual(first.balances.available, D("90.00"))


class TestReconciliationAcrossSteps(LedgerTestCase):
    def test_reconcile_after_each_step_kind(self) -> None:
        ledger = self.ledger
        ledger.reserve("below", D("10.00"))
        self.assertTrue(ledger.reconcile().balanced)
        ledger.settle("below", D("6.00"))
        self.assertTrue(ledger.reconcile().balanced)
        ledger.reserve("exact", D("20.00"))
        ledger.settle("exact", D("20.00"))
        self.assertTrue(ledger.reconcile().balanced)
        ledger.reserve("above", D("15.00"))
        ledger.settle("above", D("18.00"))
        self.assertTrue(ledger.reconcile().balanced)
        ledger.reserve("released", D("9.00"))
        ledger.release("released")
        self.assertTrue(ledger.reconcile().balanced)
        ledger.reserve("open", D("7.00"))
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced)
        self.assertEqual(rec.total_held, D("61.00"))
        self.assertEqual(rec.total_excess, D("3.00"))
        self.assertEqual(rec.total_settled, D("44.00"))
        self.assertEqual(rec.total_released, D("13.00"))
        self.assertEqual(rec.reserved, D("7.00"))
        self.assertEqual(rec.left, rec.right)

    def test_excess_counted_in_reconciliation(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        self.ledger.settle("a", D("12.00"))
        rec = self.ledger.reconcile()
        self.assertEqual(rec.left, D("12.00"))
        self.assertEqual(rec.right, D("12.00"))

    def test_reconcile_detects_corruption(self) -> None:
        self.ledger.reserve("a", D("10.00"))
        self.ledger._total_held += D("1.00")  # simulate a broken invariant
        with self.assertRaises(LedgerError):
            self.ledger.reconcile()


if __name__ == "__main__":
    unittest.main()
