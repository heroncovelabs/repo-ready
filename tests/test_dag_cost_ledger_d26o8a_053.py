import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_053 import (
    DuplicateStepError,
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
)


class TestBalances(unittest.TestCase):
    def test_fresh_ledger_is_fully_available(self) -> None:
        snap = WorkflowCostLedger("10").snapshot()
        self.assertEqual(snap.cap, Decimal("10.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("plan", "4.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))

        entry = ledger.settle("plan", "1.25")
        snap = ledger.snapshot()
        self.assertEqual(entry.released, Decimal("2.75"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.available, Decimal("8.75"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("build", "3")
        entry = ledger.release("build")
        self.assertEqual(entry.released, Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_settle_for_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("build", "3")
        entry = ledger.settle("build", "3")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_multi_step_totals(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "7.5")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("20.00"))
        self.assertEqual(snap.settled, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("72.50"))


class TestCentRounding(unittest.TestCase):
    def test_half_cent_rounds_up(self) -> None:
        ledger = WorkflowCostLedger("1.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("1.01"))

    def test_amounts_quantized_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        entry = ledger.reserve("s", Decimal("0.125"))
        self.assertEqual(entry.hold, Decimal("0.13"))
        settled = ledger.settle("s", "0.004")
        self.assertEqual(settled.settled, Decimal("0.00"))
        self.assertEqual(settled.released, Decimal("0.13"))

    def test_no_float_drift_across_many_steps(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_accepts_int_and_decimal_inputs(self) -> None:
        ledger = WorkflowCostLedger(7)
        ledger.reserve("x", Decimal("2.5"))
        self.assertEqual(ledger.snapshot().available, Decimal("4.50"))


class TestRejections(unittest.TestCase):
    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("s", 1.5)
        with self.assertRaises(TypeError):
            ledger.reserve("s", True)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("s", "-0.01")
        ledger.reserve("s", "1")
        with self.assertRaises(ValueError):
            ledger.settle("s", "-1")

    def test_rejects_non_finite_and_malformed(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("s", "NaN")
        with self.assertRaises(ValueError):
            ledger.reserve("s", "abc")

    def test_rejects_empty_step_id(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("10").reserve("  ", "1")


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        # Refused operation leaves balances and log untouched.
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_may_exactly_fill_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "9")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_release_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_unreserved_refused(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            WorkflowCostLedger("10").release("ghost")

    def test_failed_transitions_do_not_change_balances(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        before = ledger.snapshot()
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "1")
        self.assertEqual(ledger.snapshot(), before)


class TestAuditAndSnapshots(unittest.TestCase):
    def test_audit_log_is_ordered_and_contiguous(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "0")
        self.assertEqual(len(ledger.audit_log), 1)

    def test_snapshot_dict_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "3.333")
            ledger.settle("a", "1.111")
            return ledger.snapshot().to_dict()

        first = run()
        self.assertEqual(first, run())
        self.assertEqual(first, {
            "cap": "10.00",
            "reserved": "0.00",
            "settled": "1.11",
            "available": "8.89",
        })

    def test_audit_entry_to_dict(self) -> None:
        ledger = WorkflowCostLedger("10")
        entry = ledger.reserve("a", "1.5")
        self.assertEqual(entry.to_dict(), {
            "sequence": 1,
            "action": "reserve",
            "step_id": "a",
            "hold": "1.50",
            "settled": "0.00",
            "released": "0.00",
        })


class TestReconcile(unittest.TestCase):
    def test_clean_ledger_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "2.5")
        ledger.release("b")
        report = ledger.reconcile()
        self.assertTrue(report.ok)
        self.assertEqual(report.problems, ())

    def test_empty_ledger_reconciles(self) -> None:
        self.assertTrue(WorkflowCostLedger("0").reconcile().ok)


if __name__ == "__main__":
    unittest.main()
