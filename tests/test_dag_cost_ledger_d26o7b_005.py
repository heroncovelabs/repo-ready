import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_005 import (
    BudgetExceededError,
    LedgerError,
    StepStateError,
    WorkflowCostLedger,
)


class _LedgerCase(unittest.TestCase):
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced, report)
        self.assertEqual(
            report.holds_total + report.excess_total,
            report.settled + report.released + report.open_holds,
        )
        bal = ledger.balance()
        self.assertEqual(bal.cap, bal.reserved + bal.settled + bal.available)


class TestBalances(_LedgerCase):
    def test_cap_and_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        bal = ledger.balance()
        self.assertEqual(bal.cap, Decimal("10.00"))
        self.assertEqual(bal.reserved, Decimal("0.00"))
        self.assertEqual(bal.settled, Decimal("0.00"))
        self.assertEqual(bal.available, Decimal("10.00"))
        self.assertBalanced(ledger)

    def test_reserve_then_settle_exact_reconciles(self) -> None:
        ledger = WorkflowCostLedger(Decimal("10.00"))
        ledger.reserve("a", Decimal("4.00"))
        self.assertBalanced(ledger)
        self.assertEqual(ledger.balance().reserved, Decimal("4.00"))
        ledger.settle("a", Decimal("4.00"))
        self.assertBalanced(ledger)
        self.assertEqual(ledger.balance().settled, Decimal("4.00"))
        self.assertEqual(ledger.balance().available, Decimal("6.00"))

    def test_charged_below_hold_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "3.25")
        report = ledger.reconcile()
        self.assertEqual(report.released, Decimal("1.75"))
        self.assertEqual(report.excess_total, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_reconciles_while_hold_still_open(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.00")
        report = ledger.reconcile()
        self.assertEqual(report.open_holds, Decimal("2.00"))
        self.assertEqual(report.holds_total, Decimal("7.00"))
        self.assertBalanced(ledger)

    def test_charged_above_hold_within_free_budget_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "6.00")  # excess 2.00 fits in the 6.00 free budget
        report = ledger.reconcile()
        self.assertEqual(report.excess_total, Decimal("2.00"))
        self.assertEqual(report.released, Decimal("0.00"))
        self.assertEqual(report.settled, Decimal("6.00"))
        self.assertEqual(ledger.balance().available, Decimal("4.00"))
        self.assertBalanced(ledger)

    def test_mixed_steps_reconcile_after_every_step(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        self.assertBalanced(ledger)
        ledger.reserve("below", "5.00")
        self.assertBalanced(ledger)
        ledger.reserve("exact", "4.00")
        self.assertBalanced(ledger)
        ledger.reserve("above", "3.00")
        self.assertBalanced(ledger)
        ledger.reserve("open", "2.00")
        self.assertBalanced(ledger)
        ledger.settle("below", "1.00")
        self.assertBalanced(ledger)
        ledger.settle("exact", "4.00")
        self.assertBalanced(ledger)
        ledger.settle("above", "3.50")
        self.assertBalanced(ledger)
        report = ledger.reconcile()
        self.assertEqual(report.open_holds, Decimal("2.00"))
        self.assertEqual(report.released, Decimal("4.00"))
        self.assertEqual(report.excess_total, Decimal("0.50"))
        self.assertEqual(report.settled, Decimal("8.50"))


class TestCentRounding(_LedgerCase):
    def test_half_up_to_cents_on_hold_and_cap(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.balance().cap, Decimal("10.01"))
        ledger.reserve("a", "1.005")
        self.assertEqual(ledger.balance().reserved, Decimal("1.01"))
        ledger.reserve("b", "0.004")
        self.assertEqual(ledger.balance().reserved, Decimal("1.01"))
        self.assertBalanced(ledger)

    def test_half_up_on_settlement_amount(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.004")  # rounds to 1.00, remainder 1.00 released
        report = ledger.reconcile()
        self.assertEqual(report.settled, Decimal("1.00"))
        self.assertEqual(report.released, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_no_float_drift_for_repeated_tenth(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.balance().reserved, Decimal("1.00"))
        self.assertEqual(ledger.balance().available, Decimal("0.00"))
        self.assertBalanced(ledger)


class TestPartialRefunds(_LedgerCase):
    def test_partial_refund_on_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "2.00")
        bal = ledger.balance()
        self.assertEqual(bal.reserved, Decimal("0.00"))
        self.assertEqual(bal.settled, Decimal("2.00"))
        self.assertEqual(bal.available, Decimal("8.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("3.00"))
        self.assertBalanced(ledger)

    def test_zero_charge_releases_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.balance().available, Decimal("10.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("5.00"))
        self.assertBalanced(ledger)

    def test_released_budget_can_fund_new_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "4.00")  # possible only because 4.00 was refunded
        self.assertBalanced(ledger)


class TestOverBudget(_LedgerCase):
    def test_hold_over_cap_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.00")
        before = ledger.balance()
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.balance(), before)
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])
        self.assertBalanced(ledger)

    def test_hold_exactly_at_cap_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.balance().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_excess_over_free_budget_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available is now 1.00
        before = ledger.balance()
        entries_before = len(ledger.audit_log())
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
        self.assertEqual(ledger.balance(), before)
        self.assertEqual(len(ledger.audit_log()), entries_before)
        self.assertBalanced(ledger)
        # Step is still open and can still be settled within the free budget.
        ledger.settle("a", "5.00")
        self.assertBalanced(ledger)

    def test_excess_exactly_free_budget_accepted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available 1.00
        ledger.settle("a", "5.00")  # excess 1.00 == free 1.00
        self.assertEqual(ledger.balance().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1.00")


class TestInvalidInputs(_LedgerCase):
    def test_negative_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.balance().available, Decimal("10.00"))

    def test_negative_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5.00")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1.00")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.balance().reserved, Decimal("5.00"))

    def test_float_amount_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)

    def test_non_finite_amount_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "NaN")

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("", "1.00")


class TestInvalidTransitions(_LedgerCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(StepStateError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.balance().reserved, Decimal("1.00"))
        self.assertBalanced(ledger)

    def test_reserving_settled_step_again_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(StepStateError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(StepStateError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(len(ledger.audit_log()), 1)
        self.assertBalanced(ledger)

    def test_double_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        before = ledger.balance()
        with self.assertRaises(StepStateError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.balance(), before)
        self.assertBalanced(ledger)

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(StepStateError, LedgerError))


class TestSnapshotsAndAudit(_LedgerCase):
    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.balance().to_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_complete(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "5.00")  # excess 1.00
        ledger.settle("b", "1.00")  # release 2.00
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual([e.event for e in log], ["cap", "reserve", "reserve", "settle", "settle"])
        self.assertEqual([e.step_id for e in log], [None, "a", "b", "a", "b"])
        self.assertEqual(log[3].excess, Decimal("1.00"))
        self.assertEqual(log[4].released, Decimal("2.00"))
        self.assertEqual(log[-1].balance, ledger.balance())

    def test_audit_entries_are_immutable_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10")
        first = ledger.audit_log()
        ledger.reserve("a", "1.00")
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].balance.reserved, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log()), 2)


if __name__ == "__main__":
    unittest.main()
