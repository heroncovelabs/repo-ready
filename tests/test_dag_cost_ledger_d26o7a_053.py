import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_053 import (
    BudgetExceededError,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
)


class TestCreationAndSnapshot(unittest.TestCase):
    def test_fresh_ledger_is_all_available(self) -> None:
        snap = WorkflowCostLedger("10").snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap_usd": "10.00",
            "reserved_usd": "0.00",
            "settled_usd": "0.00",
            "available_usd": "10.00",
        })

    def test_cap_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(WorkflowCostLedger("1.005").snapshot().cap_usd, Decimal("1.01"))
        self.assertEqual(WorkflowCostLedger("1.004").snapshot().cap_usd, Decimal("1.00"))

    def test_invalid_cap_rejected(self) -> None:
        for bad in (-1, "-0.01", "abc", "NaN", "Infinity", 10.0, True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                WorkflowCostLedger(bad)  # type: ignore[arg-type]

    def test_zero_cap_allowed(self) -> None:
        self.assertEqual(WorkflowCostLedger(0).snapshot().available_usd, Decimal("0.00"))


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "4.00"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("4.00"))
        self.assertEqual(snap.available_usd, Decimal("6.00"))

        self.assertEqual(ledger.settle("fetch", "1.25"), Decimal("1.25"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("1.25"))
        self.assertEqual(snap.available_usd, Decimal("8.75"))

    def test_exact_cent_rounding_on_charge(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.005")  # 4.01 held
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("4.01"))
        charged = ledger.settle("a", "3.333")  # charged 3.33, refund 0.68
        self.assertEqual(charged, Decimal("3.33"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("6.67"))

    def test_settle_at_full_hold_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        self.assertEqual(ledger.audit_log[-1].released_usd, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("3.00"))

    def test_settle_zero_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", 0), Decimal("0.00"))
        self.assertEqual(ledger.audit_log[-1].released_usd, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("5.00"))

    def test_multi_step_running_balances(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "3")
        ledger.settle("a", "2.50")
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap_usd": "10.00",
            "reserved_usd": "3.00",
            "settled_usd": "2.50",
            "available_usd": "4.50",
        })


class TestReleaseAndBudget(unittest.TestCase):
    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        self.assertEqual(ledger.release("a"), Decimal("6.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))

    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertEqual(ledger.snapshot().available_usd, Decimal("3.00"))

    def test_reservation_exactly_available_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_reservation_counts_settled_spend(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "9")
        ledger.settle("a", "9")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_charge_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))
        self.assertEqual(len(ledger.audit_log), 1)


class TestInvalidInputsAndTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.01")

    def test_malformed_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "", "NaN", "Infinity", 1.5, True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)  # type: ignore[arg-type]
        self.assertEqual(ledger.audit_log, ())

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_errors_are_ledger_and_value_errors(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")
        ledger.settle("a", "3.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual(log[2].amount_usd, Decimal("3.50"))
        self.assertEqual(log[2].released_usd, Decimal("0.50"))
        self.assertEqual(log[3].released_usd, Decimal("2.00"))
        self.assertEqual(log[3].amount_usd, Decimal("0.00"))

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_reconcile_consistent_ledger(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "3")
        ledger.reserve("b", "5")
        snap = ledger.reconcile()
        self.assertEqual(snap.as_dict(), {
            "cap_usd": "10.00",
            "reserved_usd": "5.00",
            "settled_usd": "3.00",
            "available_usd": "2.00",
        })

    def test_reconcile_empty_ledger(self) -> None:
        self.assertEqual(WorkflowCostLedger("3").reconcile().available_usd, Decimal("3.00"))


if __name__ == "__main__":
    unittest.main()
