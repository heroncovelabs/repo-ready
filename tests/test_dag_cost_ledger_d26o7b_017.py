import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_017 import (
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
)


class LedgerTestCase(unittest.TestCase):
    def new(self, cap: object = "100.00") -> WorkflowCostLedger:
        return WorkflowCostLedger("wf-1", cap)

    def assertReconciles(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds+excess={rec.left} != settled+released+open={rec.right}",
        )
        self.assertEqual(rec.difference, Decimal("0.00"))


class TestBalances(LedgerTestCase):
    def test_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "30.00")
        self.assertReconciles(ledger)
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("30.00"),
                settled=Decimal("0.00"),
                available=Decimal("70.00"),
            ),
        )
        ledger.settle("a", "20")
        self.assertReconciles(ledger)
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("80.00"))

    def test_snapshot_to_dict_is_deterministic_text(self) -> None:
        ledger = self.new("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_sequenced(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "12")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log], [
            ("reserve", "a"),
            ("reserve", "b"),
            ("settle", "a"),
            ("release", "b"),
        ])
        self.assertEqual(log[2].amount, Decimal("12.00"))
        self.assertEqual(log[2].excess, Decimal("2.00"))
        self.assertEqual(log[3].released, Decimal("20.00"))


class TestExactCentRounding(LedgerTestCase):
    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "0.005")
        ledger.reserve("b", "0.004")
        ledger.reserve("c", "1.005")
        self.assertEqual(ledger.audit_log()[0].amount, Decimal("0.01"))
        self.assertEqual(ledger.audit_log()[1].amount, Decimal("0.00"))
        self.assertEqual(ledger.audit_log()[2].amount, Decimal("1.01"))
        self.assertReconciles(ledger)

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "9.995")  # rounds to 10.00, no refund
        self.assertEqual(ledger.snapshot().settled, Decimal("10.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_cap_rounds_to_cents(self) -> None:
        ledger = self.new("0.335")
        self.assertEqual(ledger.workflow_cap_usd, Decimal("0.34"))

    def test_decimal_sums_are_exact_no_float_drift(self) -> None:
        ledger = self.new("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_floats_are_rejected(self) -> None:
        ledger = self.new("100")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            self.new(10.0)

    def test_booleans_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.new().reserve("a", True)

    def test_non_finite_and_malformed_amounts_are_rejected(self) -> None:
        ledger = self.new("100")
        for bad in ("NaN", "Infinity", "abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())


class TestPartialRefunds(LedgerTestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "25.00")
        ledger.settle("a", "18.40")
        self.assertReconciles(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.settled, Decimal("18.40"))
        self.assertEqual(rec.released, Decimal("6.60"))
        self.assertEqual(rec.excess, Decimal("0.00"))
        self.assertEqual(rec.still_on_hold, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("81.60"))

    def test_charge_of_zero_refunds_full_hold(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "5")
        ledger.settle("a", "0")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile().released, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("100.00"))

    def test_refund_is_recorded_in_audit_entry(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "25")
        ledger.settle("a", "18.4")
        entry = ledger.audit_log()[-1]
        self.assertEqual(entry.released, Decimal("6.60"))
        self.assertEqual(entry.excess, Decimal("0.00"))

    def test_partial_refunds_across_steps_reconcile(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        self.assertReconciles(ledger)
        ledger.settle("a", "3")
        self.assertReconciles(ledger)
        ledger.settle("b", "7")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile().released, Decimal("10.00"))


class TestChargeAtAndAboveHold(LedgerTestCase):
    def test_charge_exactly_at_hold_has_no_refund_or_excess(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "12.34")
        self.assertReconciles(ledger)
        ledger.settle("a", "12.34")
        self.assertReconciles(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.settled, Decimal("12.34"))
        self.assertEqual(rec.released, Decimal("0.00"))
        self.assertEqual(rec.excess, Decimal("0.00"))

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        ledger.settle("a", "15")  # excess 5, free budget 80 covers it
        self.assertReconciles(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds, Decimal("20.00"))
        self.assertEqual(rec.excess, Decimal("5.00"))
        self.assertEqual(rec.settled, Decimal("15.00"))
        self.assertEqual(rec.released, Decimal("0.00"))
        self.assertEqual(rec.still_on_hold, Decimal("10.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("10.00"))
        self.assertEqual(snap.settled, Decimal("15.00"))
        self.assertEqual(snap.available, Decimal("75.00"))
        ledger.settle("b", "9.99")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile().released, Decimal("0.01"))

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = self.new("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")  # other hold 10 + charge 10.01 > 20
        self.assertReconciles(ledger)
        # refused settlement leaves the step open and the books untouched
        self.assertEqual(ledger.snapshot().reserved, Decimal("20.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        ledger.settle("a", "10")
        self.assertReconciles(ledger)

    def test_excess_consumes_budget_for_later_reservations(self) -> None:
        ledger = self.new("30")
        ledger.reserve("a", "10")
        ledger.settle("a", "25")  # excess 15, free was 20
        self.assertReconciles(ledger)
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_hold_charge_with_no_free_budget_is_refused(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "40")
        ledger.reserve("b", "60")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "40.01")
        self.assertReconciles(ledger)
        ledger.settle("a", "40")
        self.assertReconciles(ledger)

    def test_over_hold_charge_filling_cap_exactly_is_accepted(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "40")
        ledger.reserve("b", "10")
        ledger.settle("a", "70")  # excess 30, free budget 50 covers it
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().available, Decimal("20.00"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("b", "30.01")  # 70 + 30.01 > 100
        self.assertReconciles(ledger)
        ledger.settle("b", "30")  # lands exactly on the cap
        self.assertReconciles(ledger)
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestReleaseAndReconcileStates(LedgerTestCase):
    def test_released_step_reconciles(self) -> None:
        ledger = self.new("50")
        ledger.reserve("a", "20")
        self.assertReconciles(ledger)
        ledger.release("a")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile().released, Decimal("20.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("50.00"))

    def test_still_open_step_reconciles(self) -> None:
        ledger = self.new("50")
        ledger.reserve("a", "20")
        ledger.reserve("b", "5")
        ledger.settle("b", "6")
        self.assertReconciles(ledger)
        self.assertEqual(ledger.reconcile().still_on_hold, Decimal("20.00"))

    def test_mixed_steps_reconcile_after_every_step(self) -> None:
        ledger = self.new("100")
        ledger.reserve("below", "10")
        self.assertReconciles(ledger)
        ledger.reserve("exact", "10")
        self.assertReconciles(ledger)
        ledger.reserve("above", "10")
        self.assertReconciles(ledger)
        ledger.reserve("released", "10")
        self.assertReconciles(ledger)
        ledger.settle("below", "4.25")
        self.assertReconciles(ledger)
        ledger.settle("exact", "10")
        self.assertReconciles(ledger)
        ledger.settle("above", "13")
        self.assertReconciles(ledger)
        ledger.release("released")
        self.assertReconciles(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds, Decimal("40.00"))
        self.assertEqual(rec.excess, Decimal("3.00"))
        self.assertEqual(rec.settled, Decimal("27.25"))
        self.assertEqual(rec.released, Decimal("15.75"))
        self.assertEqual(rec.still_on_hold, Decimal("0.00"))


class TestOverBudgetRefusal(LedgerTestCase):
    def test_reserve_past_cap_refused(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "60")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "40.01")
        self.assertReconciles(ledger)
        self.assertEqual(
            [(e.action, e.step_id) for e in ledger.audit_log()], [("reserve", "a")]
        )

    def test_reserve_up_to_cap_accepted(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_reserve_counts_settled_spend(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "50")
        ledger.settle("a", "50")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "50.01")
        self.assertReconciles(ledger)

    def test_over_budget_is_a_ledger_error(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestInvalidInputsAndTransitions(LedgerTestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = self.new("100")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")
        with self.assertRaises(ValueError):
            self.new("-1")
        self.assertReconciles(ledger)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "5")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        self.assertReconciles(ledger)

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = self.new("100")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log(), ())

    def test_double_settle_rejected(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "5")
        ledger.settle("a", "4")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "4")
        self.assertReconciles(ledger)

    def test_settle_after_release_rejected(self) -> None:
        ledger = self.new("100")
        ledger.reserve("a", "5")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertReconciles(ledger)

    def test_release_unreserved_or_closed_step_rejected(self) -> None:
        ledger = self.new("100")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertReconciles(ledger)

    def test_blank_identifiers_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("  ", "10")
        ledger = self.new("100")
        with self.assertRaises(ValueError):
            ledger.reserve("", "1")

    def test_refused_operations_do_not_enter_audit_log(self) -> None:
        ledger = self.new("10")
        ledger.reserve("a", "5")
        for call in (
            lambda: ledger.reserve("a", "1"),
            lambda: ledger.reserve("b", "6"),
            lambda: ledger.settle("zzz", "1"),
            lambda: ledger.settle("a", "-1"),
        ):
            with self.assertRaises((LedgerError, ValueError)):
                call()
        self.assertEqual(len(ledger.audit_log()), 1)
        self.assertReconciles(ledger)


if __name__ == "__main__":
    unittest.main()
