import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_003 import (
    BalanceSnapshot,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
)

D = Decimal


class _Base(unittest.TestCase):
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        result = ledger.reconcile()
        self.assertTrue(result.balanced, f"unbalanced: difference={result.difference}")
        self.assertEqual(result.difference, D("0.00"))


class TestBalances(_Base):
    """C1: cap, holds, settled charges and released remainders in Decimal."""

    def test_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("10.00"))
        self.assertEqual(snap.reserved, D("4.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("6.00"))
        ledger.settle("a", "3.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("3.00"))
        self.assertEqual(snap.available, D("7.00"))
        self.assertEqual(snap.released, D("1.00"))
        self.assertIsInstance(snap.available, Decimal)

    def test_no_float_inputs_are_accepted(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)

    def test_int_and_str_inputs_are_exact(self) -> None:
        ledger = WorkflowCostLedger(1)
        ledger.reserve("a", "0.10")
        ledger.reserve("b", 0)
        self.assertEqual(ledger.snapshot().reserved, D("0.10"))


class TestCentRounding(_Base):
    """C4: exact cent rounding, half-up, applied to every amount."""

    def test_cap_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(WorkflowCostLedger("1.005").workflow_cap_usd, D("1.01"))
        self.assertEqual(WorkflowCostLedger("1.004").workflow_cap_usd, D("1.00"))

    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.125")
        self.assertEqual(ledger.snapshot().reserved, D("0.13"))

    def test_charge_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.005")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("1.01"))
        self.assertEqual(snap.released, D("0.99"))
        self.assertBalanced(ledger)

    def test_rounding_is_applied_before_budget_check(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        # 0.994 is held as 0.99, leaving exactly 0.01 free; the budget check
        # must use the rounded hold, so a 0.02 hold is refused.
        ledger.reserve("a", "0.994")
        self.assertEqual(ledger.snapshot().available, D("0.01"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.02")


class TestNegativeTinyAmounts(_Base):
    """The sign is checked before rounding: -0.004 must never become -0.00."""

    def test_negative_tiny_cap_is_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-0.004")

    def test_negative_tiny_cap_as_decimal_is_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(D("-0.004"))

    def test_negative_tiny_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.004")
        self.assertNotIn("a", [e.step_id for e in ledger.audit_log])
        self.assertBalanced(ledger)

    def test_negative_tiny_charge_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.004")
        # The step stays open and the ledger is unchanged.
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        ledger.settle("a", "0.50")
        self.assertBalanced(ledger)

    def test_negative_cent_amounts_are_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.01")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", -1)

    def test_non_finite_and_malformed_amounts_are_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("NaN", "Infinity", "abc", D("NaN"), None, True):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log, ())


class TestSettlementRefunds(_Base):
    """C4: partial refunds (released remainders) on settlement."""

    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "3.25")
        snap = ledger.snapshot()
        self.assertEqual(snap.released, D("1.75"))
        self.assertEqual(snap.available, D("6.75"))
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.released, D("0.00"))
        self.assertEqual(snap.settled, D("5.00"))
        self.assertEqual(snap.excess, D("0.00"))
        self.assertBalanced(ledger)

    def test_full_release_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.release("a")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.released, D("4.00"))
        self.assertEqual(snap.available, D("10.00"))
        self.assertBalanced(ledger)

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().released, D("4.00"))
        self.assertBalanced(ledger)


class TestOverBudget(_Base):
    """C2 / C4: over-budget refusal, and accepted excess when budget covers it."""

    def test_hold_beyond_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().available, D("3.00"))
        self.assertBalanced(ledger)

    def test_hold_exactly_filling_cap_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_excess_not_covered(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.99")  # available is now 0.01
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "4.02")
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.50")  # excess 0.50, free budget 6.00
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("4.50"))
        self.assertEqual(snap.excess, D("0.50"))
        self.assertEqual(snap.released, D("0.00"))
        self.assertEqual(snap.available, D("5.50"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_accepted_up_to_exact_free_budget(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")  # free budget is 4.00 for the excess
        ledger.settle("a", "8.00")   # excess 4.00 exactly fills budget
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertBalanced(ledger)

    def test_refused_excess_leaves_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "8.01")
        self.assertEqual(ledger.snapshot().reserved, D("6.00"))
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        ledger.settle("a", "8.00")
        self.assertBalanced(ledger)


class TestReconciliation(_Base):
    """Reconcile after each kind of step: below, at, above hold; released; open."""

    def test_balanced_after_charged_below_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        self.assertBalanced(ledger)
        ledger.settle("a", "1.25")
        self.assertBalanced(ledger)

    def test_balanced_after_charged_exactly_at_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.00")
        self.assertBalanced(ledger)

    def test_balanced_after_charged_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.75")
        result = ledger.reconcile()
        self.assertEqual(result.excess, D("0.75"))
        self.assertEqual(result.holds + result.excess, D("3.75"))
        self.assertTrue(result.balanced)

    def test_balanced_after_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.release("a")
        self.assertBalanced(ledger)

    def test_balanced_while_still_open(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        result = ledger.reconcile()
        self.assertEqual(result.reserved, D("5.00"))
        self.assertTrue(result.balanced)

    def test_balanced_across_mixed_workflow(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("below", "5.00")
        ledger.reserve("at", "4.00")
        ledger.reserve("above", "3.00")
        ledger.reserve("released", "2.00")
        ledger.reserve("open", "1.00")
        self.assertBalanced(ledger)
        ledger.settle("below", "2.10")
        self.assertBalanced(ledger)
        ledger.settle("at", "4.00")
        self.assertBalanced(ledger)
        ledger.settle("above", "3.80")
        self.assertBalanced(ledger)
        ledger.release("released")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().excess, D("0.80"))


class TestInvalidTransitions(_Base):
    """C2 / C4: duplicate reservations, unreserved settlement, and bad states."""

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertBalanced(ledger)

    def test_duplicate_reservation_refused_after_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "0.50")
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_settle_twice_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.50")
        self.assertBalanced(ledger)

    def test_release_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_release_unknown_step_refused(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            WorkflowCostLedger("10").release("ghost")

    def test_empty_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(InvalidTransitionError):
                ledger.reserve(bad, "1.00")


class TestSnapshotsAndAudit(_Base):
    """C3: deterministic snapshots and ordered audit entries."""

    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "4.50")
        ledger.release("b")
        return ledger

    def test_snapshot_is_deterministic(self) -> None:
        self.assertEqual(self._run().snapshot(), self._run().snapshot())
        self.assertEqual(self._run().audit_log, self._run().audit_log)

    def test_snapshot_is_immutable_and_point_in_time(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        first = ledger.snapshot()
        ledger.reserve("a", "1.00")
        self.assertIsInstance(first, BalanceSnapshot)
        self.assertEqual(first.reserved, D("0.00"))
        with self.assertRaises(Exception):
            first.reserved = D("9")  # type: ignore[misc]

    def test_audit_log_is_ordered_with_balances(self) -> None:
        log = self._run().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "a", D("4.00")),
                (2, "reserve", "b", D("3.00")),
                (3, "settle", "a", D("4.50")),
                (4, "release", "b", D("3.00")),
            ],
        )
        self.assertEqual([e.available_after for e in log],
                         [D("6.00"), D("3.00"), D("2.50"), D("5.50")])

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        for action in (
            lambda: ledger.reserve("b", "2.00"),
            lambda: ledger.reserve("a", "0.10"),
            lambda: ledger.settle("zzz", "1.00"),
            lambda: ledger.settle("a", "-0.004"),
        ):
            with self.assertRaises((OverBudgetError, InvalidTransitionError,
                                    InvalidAmountError)):
                action()
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve"])


if __name__ == "__main__":
    unittest.main()
