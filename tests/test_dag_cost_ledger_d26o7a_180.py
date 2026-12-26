import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_180 import (
    BalanceSnapshot,
    BudgetExceededError,
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class _LedgerCase(unittest.TestCase):
    def ledger(self, cap: str = "100.00") -> WorkflowCostLedger:
        return WorkflowCostLedger("wf-1", D(cap))

    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds {rec.holds_total} + excess {rec.excess_total} != "
            f"settled {rec.settled_total} + released {rec.released_total} + "
            f"on_hold {rec.on_hold}",
        )


class TestBalances(_LedgerCase):
    def test_reserve_reduces_available_and_snapshot_is_deterministic(self) -> None:
        ledger = self.ledger("50.00")
        ledger.reserve("a", "20.00")
        snap = ledger.snapshot()
        self.assertEqual(snap, BalanceSnapshot(D("50.00"), D("20.00"), D("0.00"), D("30.00")))
        self.assertEqual(snap.as_dict(), {
            "cap": "50.00", "reserved": "20.00", "settled": "0.00", "available": "30.00",
        })
        self.assertEqual(ledger.snapshot(), snap)

    def test_cap_is_quantized_to_cents(self) -> None:
        ledger = WorkflowCostLedger("wf", "10")
        self.assertEqual(ledger.snapshot().cap, D("10.00"))


class TestExactCentRounding(_LedgerCase):
    def test_half_up_rounding_to_cents(self) -> None:
        ledger = self.ledger("100")
        self.assertEqual(ledger.reserve("a", "0.005"), D("0.01"))
        self.assertEqual(ledger.reserve("b", "0.015"), D("0.02"))
        self.assertEqual(ledger.reserve("c", "0.004"), D("0.00"))
        self.assertEqual(ledger.snapshot().reserved, D("0.03"))
        self.assertEqual(ledger.available(), D("99.97"))
        self.assertBalanced(ledger)

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "1.00")
        released = ledger.settle("a", "0.333")
        self.assertEqual(released, D("0.67"))
        self.assertEqual(ledger.snapshot().settled, D("0.33"))
        self.assertBalanced(ledger)

    def test_decimal_sums_are_exact(self) -> None:
        ledger = self.ledger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertEqual(ledger.available(), D("0.00"))

    def test_float_inputs_are_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("wf", 10.0)

    def test_non_finite_and_bool_are_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", True)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "abc")


class TestPartialRefunds(_LedgerCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.settle("a", "3.25"), D("6.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("3.25"))
        self.assertEqual(snap.available, D("96.75"))
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.settle("a", "10.00"), D("0.00"))
        self.assertEqual(ledger.snapshot().settled, D("10.00"))
        self.assertBalanced(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.settle("a", "0"), D("10.00"))
        self.assertEqual(ledger.available(), D("100.00"))
        self.assertBalanced(ledger)

    def test_released_step_reconciles(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.release("a"), D("10.00"))
        self.assertEqual(ledger.available(), D("100.00"))
        self.assertBalanced(ledger)

    def test_open_step_reconciles(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().on_hold, D("10.00"))


class TestOverage(_LedgerCase):
    def test_overage_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.settle("a", "12.50"), D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("12.50"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("87.50"))
        self.assertEqual(ledger.reconcile().excess_total, D("2.50"))
        self.assertBalanced(ledger)

    def test_overage_exactly_equal_to_free_budget_is_accepted(self) -> None:
        ledger = self.ledger("20.00")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "5.00")
        # free budget is 5.00; excess of 'a' is 5.00
        ledger.settle("a", "15.00")
        self.assertEqual(ledger.available(), D("0.00"))
        self.assertBalanced(ledger)

    def test_overage_beyond_free_budget_is_refused_and_state_unchanged(self) -> None:
        ledger = self.ledger("20.00")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "5.00")
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "15.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log()), 2)
        self.assertBalanced(ledger)
        # step is still open and can still be settled within budget
        self.assertEqual(ledger.settle("a", "10.00"), D("0.00"))
        self.assertBalanced(ledger)

    def test_overage_reconciles_with_other_steps(self) -> None:
        ledger = self.ledger("50.00")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "10.00")
        ledger.reserve("c", "10.00")
        ledger.settle("a", "13.00")   # overage 3.00
        self.assertBalanced(ledger)
        ledger.settle("b", "4.00")    # refund 6.00
        self.assertBalanced(ledger)
        ledger.release("c")           # refund 10.00
        self.assertBalanced(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds_total, D("30.00"))
        self.assertEqual(rec.excess_total, D("3.00"))
        self.assertEqual(rec.settled_total, D("17.00"))
        self.assertEqual(rec.released_total, D("16.00"))
        self.assertEqual(rec.on_hold, D("0.00"))


class TestOverBudgetRefusal(_LedgerCase):
    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])
        self.assertBalanced(ledger)

    def test_reserve_exactly_available_is_accepted(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.available(), D("0.00"))
        self.assertBalanced(ledger)

    def test_reserve_after_settled_overage_uses_settled_spend(self) -> None:
        ledger = self.ledger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5.00")
        self.assertBalanced(ledger)

    def test_reserve_refused_does_not_record_step(self) -> None:
        ledger = self.ledger("1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2.00")
        ledger.reserve("a", "1.00")  # step id still free
        self.assertBalanced(ledger)


class TestInvalidAmounts(_LedgerCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("wf", D("-1"))

    def test_negative_reserve_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log(), ())

    def test_negative_settle_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "5.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.snapshot().reserved, D("5.00"))
        self.assertBalanced(ledger)

    def test_invalid_step_id_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve(None, "1.00")  # type: ignore[arg-type]


class TestInvalidTransitions(_LedgerCase):
    def test_duplicate_open_reservation_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertBalanced(ledger)

    def test_duplicate_after_settlement_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_duplicate_after_release_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log(), ())

    def test_release_unreserved_step_rejected(self) -> None:
        ledger = self.ledger()
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_double_settle_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "5.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, D("2.00"))
        self.assertBalanced(ledger)

    def test_settle_after_release_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "5.00")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertBalanced(ledger)

    def test_release_after_settle_rejected(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "5.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        self.assertBalanced(ledger)

    def test_all_transition_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))
        self.assertTrue(issubclass(DuplicateStepError, LedgerError))
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))


class TestAuditLog(_LedgerCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = self.ledger("100")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "5.00")
        ledger.settle("a", "12.00")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])

        settle = log[2]
        self.assertEqual(settle.hold, D("10.00"))
        self.assertEqual(settle.charged, D("12.00"))
        self.assertEqual(settle.released, D("0.00"))
        self.assertEqual(settle.excess, D("2.00"))
        self.assertEqual(settle.snapshot, BalanceSnapshot(
            D("100.00"), D("5.00"), D("12.00"), D("83.00")))
        self.assertEqual(log[3].snapshot.available, D("100.00") - D("12.00"))

    def test_log_is_read_only_copy(self) -> None:
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = self.ledger("5.00")
        ledger.reserve("a", "5.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("zzz", "1.00")
        self.assertEqual(len(ledger.audit_log()), 1)


if __name__ == "__main__":
    unittest.main()
