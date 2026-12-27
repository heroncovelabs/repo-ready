import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_041 import (
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


def snap(ledger: WorkflowCostLedger) -> tuple[str, str, str, str]:
    s = ledger.snapshot()
    return (str(s.cap), str(s.reserved), str(s.settled), str(s.available))


class ReconcileMixin:
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        r = ledger.reconcile()
        self.assertTrue(r.balanced, r)
        s = ledger.snapshot()
        # cap = reserved + settled + available at every point
        self.assertEqual(s.cap, s.reserved + s.settled + s.available)


class TestRounding(ReconcileMixin, unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("100.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("100.01"))
        ledger.reserve("a", "0.125")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.13"))
        ledger.settle("a", "0.124")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.12"))
        self.assertEqual(ledger.snapshot().available, Decimal("100.01") - Decimal("0.12"))
        self.assertBalanced(ledger)

    def test_decimal_arithmetic_is_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_float_inputs_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)
        self.assertEqual(snap(ledger), ("10.00", "0.00", "0.00", "10.00"))

    def test_non_finite_and_malformed_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("NaN", "Infinity", "abc", True, None):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        # -0.004 is negative before rounding and must be refused too
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        ledger.reserve("b", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "-1")
        self.assertBalanced(ledger)


class TestPartialRefunds(ReconcileMixin, unittest.TestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "40.00")
        self.assertBalanced(ledger)
        s = ledger.settle("a", "12.34")
        self.assertEqual(snap(ledger), ("100.00", "0.00", "12.34", "87.66"))
        self.assertEqual(s.available, Decimal("87.66"))
        self.assertEqual(ledger.audit_log()[-1].released, Decimal("27.66"))
        self.assertEqual(ledger.state_of("a"), StepState.SETTLED)
        self.assertBalanced(ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.settle("a", "20.00")
        self.assertEqual(snap(ledger), ("50.00", "0.00", "20.00", "30.00"))
        self.assertEqual(ledger.audit_log()[-1].released, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.settle("a", "0")
        self.assertEqual(snap(ledger), ("50.00", "0.00", "0.00", "50.00"))
        self.assertBalanced(ledger)

    def test_released_step_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        ledger.release("a")
        self.assertEqual(snap(ledger), ("50.00", "0.00", "0.00", "50.00"))
        self.assertEqual(ledger.state_of("a"), StepState.RELEASED)
        self.assertBalanced(ledger)

    def test_open_hold_counts_as_reserved(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        self.assertEqual(snap(ledger), ("50.00", "20.00", "0.00", "30.00"))
        self.assertEqual(ledger.reconcile().still_on_hold, Decimal("20.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_is_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        before = snap(ledger)
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(snap(ledger), before)
        self.assertEqual(ledger.state_of("a"), StepState.RESERVED)
        self.assertBalanced(ledger)
        ledger.settle("a", "10")  # still settleable at the hold
        self.assertBalanced(ledger)

    def test_reconcile_across_mixed_steps(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("below", "30")
        self.assertBalanced(ledger)
        ledger.reserve("exact", "25")
        self.assertBalanced(ledger)
        ledger.reserve("released", "20")
        self.assertBalanced(ledger)
        ledger.reserve("open", "15")
        self.assertBalanced(ledger)
        ledger.settle("below", "7.50")
        self.assertBalanced(ledger)
        ledger.settle("exact", "25")
        self.assertBalanced(ledger)
        ledger.release("released")
        self.assertBalanced(ledger)
        with self.assertRaises(LedgerError):
            ledger.settle("open", "15.01")
        self.assertBalanced(ledger)
        r = ledger.reconcile()
        self.assertEqual(r.holds_total, Decimal("90.00"))
        self.assertEqual(r.settled, Decimal("32.50"))
        self.assertEqual(r.released, Decimal("22.50") + Decimal("20.00"))
        self.assertEqual(r.still_on_hold, Decimal("15.00"))


class TestOverBudget(ReconcileMixin, unittest.TestCase):
    def test_reservation_over_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "40.01")
        self.assertEqual(snap(ledger), ("100.00", "60.00", "0.00", "40.00"))
        self.assertBalanced(ledger)

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertBalanced(ledger)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "80")
        ledger.settle("a", "70")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "30.01")
        ledger.reserve("b", "30")
        self.assertEqual(snap(ledger), ("100.00", "30.00", "70.00", "0.00"))
        self.assertBalanced(ledger)

    def test_refund_frees_budget_for_new_reservation(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "90")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20")
        ledger.settle("a", "10")
        ledger.reserve("b", "90")
        self.assertEqual(snap(ledger), ("100.00", "90.00", "10.00", "0.00"))
        self.assertBalanced(ledger)


class TestInvalidTransitions(ReconcileMixin, unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "5")
        ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(snap(ledger), ("100.00", "0.00", "3.00", "97.00"))
        self.assertBalanced(ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log(), ())
        self.assertBalanced(ledger)

    def test_release_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        self.assertBalanced(ledger)

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "4")
        self.assertBalanced(ledger)

    def test_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        self.assertEqual(snap(ledger), ("100.00", "0.00", "0.00", "100.00"))
        self.assertBalanced(ledger)

    def test_empty_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        for bad in ("", "   ", None, 7):
            with self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")
        self.assertBalanced(ledger)


class TestAuditAndSnapshots(unittest.TestCase):
    def test_audit_log_is_ordered_and_only_successes(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "20")
        ledger.settle("a", "4")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")])
        self.assertEqual(log[2].amount, Decimal("4.00"))
        self.assertEqual(log[2].released, Decimal("6.00"))
        self.assertEqual(log[3].released, Decimal("20.00"))

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = WorkflowCostLedger("10.00")
            ledger.reserve("x", "3.333")
            ledger.reserve("y", "2.5")
            ledger.settle("x", "1.005")
            return ledger.snapshot().to_dict()

        self.assertEqual(run(), run())
        self.assertEqual(run(), {"cap": "10.00", "reserved": "2.50",
                                 "settled": "1.01", "available": "6.49"})

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        ledger.reserve("b", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log()), 2)


if __name__ == "__main__":
    unittest.main()
