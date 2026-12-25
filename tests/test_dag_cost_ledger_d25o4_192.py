import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_192 import (
    BudgetExceededError,
    DuplicateReservationError,
    InvalidAmountError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("0.125"), Decimal("0.13"))

    def test_int_and_decimal_inputs(self) -> None:
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_float_is_refused(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(1.5)

    def test_bool_is_refused(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(True)

    def test_malformed_string_is_refused(self) -> None:
        for bad in ("", "abc", "1.2.3"):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad)

    def test_negative_is_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents("-0.01")

    def test_non_finite_is_refused(self) -> None:
        for bad in ("NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad)


class TestLedgerBasics(unittest.TestCase):
    def test_new_ledger_snapshot(self) -> None:
        ledger = WorkflowCostLedger("wf-1", "10.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.to_dict(), {
            "workflow_id": "wf-1",
            "cap_usd": "10.00",
            "reserved_usd": "0.00",
            "settled_usd": "0.00",
            "available_usd": "10.00",
        })

    def test_invalid_workflow_or_cap(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("  ", "1")
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("wf", "-1")
        with self.assertRaises(TypeError):
            WorkflowCostLedger("wf", 1.0)

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        snap = ledger.reserve("build", "4.00")
        self.assertEqual(snap.reserved_usd, Decimal("4.00"))
        self.assertEqual(snap.available_usd, Decimal("6.00"))
        snap = ledger.settle("build", "2.50")
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.50"))
        self.assertEqual(snap.available_usd, Decimal("7.50"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.released_usd, Decimal("1.50"))
        self.assertEqual(ledger.released_usd, Decimal("1.50"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("wf", "5")
        ledger.reserve("a", "2")
        snap = ledger.settle("a", "2")
        self.assertEqual(snap.available_usd, Decimal("3.00"))
        self.assertEqual(ledger.audit_log[-1].released_usd, Decimal("0.00"))

    def test_zero_actual_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("wf", "5")
        ledger.reserve("a", "2")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.settled_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("5.00"))
        self.assertEqual(ledger.audit_log[-1].released_usd, Decimal("2.00"))

    def test_release_frees_full_hold(self) -> None:
        ledger = WorkflowCostLedger("wf", "5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("5.00"))
        self.assertEqual(ledger.audit_log[-1].released_usd, Decimal("3.00"))

    def test_cent_rounding_on_reservation(self) -> None:
        ledger = WorkflowCostLedger("wf", "1")
        snap = ledger.reserve("a", "0.333")
        self.assertEqual(snap.reserved_usd, Decimal("0.33"))
        snap = ledger.reserve("b", "0.335")
        self.assertEqual(snap.reserved_usd, Decimal("0.67"))
        self.assertEqual(snap.available_usd, Decimal("0.33"))


class TestRefusals(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "6.00")
        snap = ledger.reserve("b", "4.00")
        self.assertEqual(snap.available_usd, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")

    def test_actual_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))

    def test_negative_amounts_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.50")

    def test_zero_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "0")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")

    def test_reserve_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1.00")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "0.10")

    def test_release_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")

    def test_blank_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve(bad, "1.00")  # type: ignore[arg-type]

    def test_all_refusals_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(DuplicateReservationError, LedgerError))
        self.assertTrue(issubclass(UnreservedStepError, LedgerError))
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("fetch", "1.00")
        ledger.reserve("train", "5.00")
        ledger.settle("fetch", "0.75")
        ledger.release("train")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["fetch", "train", "fetch", "train"])

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("wf", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log, ())

    def test_reconcile_matches_state(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.25")
        snap = ledger.reconcile()
        self.assertEqual(snap, ledger.snapshot())
        self.assertEqual(snap.reserved_usd, Decimal("2.00"))
        self.assertEqual(snap.settled_usd, Decimal("1.25"))
        self.assertEqual(snap.available_usd, Decimal("6.75"))

    def test_reconcile_detects_tampering(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.00")
        ledger.reserve("a", "3.00")
        ledger._holds["a"] = Decimal("4.00")
        with self.assertRaises(LedgerError):
            ledger.reconcile()

    def test_snapshot_is_deterministic(self) -> None:
        first = WorkflowCostLedger("wf", "9.99")
        second = WorkflowCostLedger("wf", "9.99")
        for ledger in (first, second):
            ledger.reserve("x", "1.11")
            ledger.settle("x", "0.37")
        self.assertEqual(first.snapshot().to_dict(), second.snapshot().to_dict())


if __name__ == "__main__":
    unittest.main()
