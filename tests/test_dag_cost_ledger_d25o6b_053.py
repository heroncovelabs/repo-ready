import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_053 import (
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    StepState,
    WorkflowLedger,
)


class _LedgerTestCase(unittest.TestCase):
    def assertBalanced(self, ledger: WorkflowLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(
            rec.balanced,
            f"holds {rec.holds_total} + excess {rec.excess_total} != settled "
            f"{rec.settled_total} + released {rec.released_total} + open {rec.open_total}",
        )

    def assertSnapshot(self, ledger: WorkflowLedger, cap, reserved, settled, available) -> None:
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal(cap))
        self.assertEqual(snap.reserved, Decimal(reserved))
        self.assertEqual(snap.settled, Decimal(settled))
        self.assertEqual(snap.available, Decimal(available))


class TestBalances(_LedgerTestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowLedger("10")
        self.assertSnapshot(ledger, "10", "0", "0", "10")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.audit_log, ())

    def test_accepts_decimal_int_and_str(self) -> None:
        ledger = WorkflowLedger(Decimal("5.5"))
        ledger.reserve("a", 2)
        ledger.reserve("b", "1.25")
        self.assertSnapshot(ledger, "5.50", "3.25", "0", "2.25")

    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowLedger(10.0)
        ledger = WorkflowLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_rejects_non_finite_and_malformed(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger("NaN")
        with self.assertRaises(LedgerError):
            WorkflowLedger("Infinity")
        with self.assertRaises(LedgerError):
            WorkflowLedger("twelve")
        with self.assertRaises(LedgerError):
            WorkflowLedger("1" + "0" * 40)

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowLedger("-0.01")

    def test_rejects_blank_step_id(self) -> None:
        ledger = WorkflowLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1")


class TestExactCentRounding(_LedgerTestCase):
    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowLedger("1")
        ledger.reserve("a", "0.005")  # -> 0.01
        ledger.reserve("b", "0.004")  # -> 0.00
        ledger.reserve("c", "0.015")  # -> 0.02
        self.assertSnapshot(ledger, "1.00", "0.03", "0.00", "0.97")
        self.assertBalanced(ledger)

    def test_thirds_do_not_drift(self) -> None:
        ledger = WorkflowLedger("1.00")
        for i in range(3):
            ledger.reserve(f"s{i}", "0.333")  # -> 0.33 each
        self.assertSnapshot(ledger, "1.00", "0.99", "0.00", "0.01")
        ledger.settle("s0", "0.335")  # -> 0.34, excess 0.01 from free 0.01
        self.assertSnapshot(ledger, "1.00", "0.66", "0.34", "0.00")
        self.assertBalanced(ledger)

    def test_settle_rounds_actual_half_up(self) -> None:
        ledger = WorkflowLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.994")  # -> 0.99, refund 0.01
        self.assertSnapshot(ledger, "10.00", "0.00", "0.99", "9.01")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.01"))
        self.assertBalanced(ledger)

    def test_snapshot_values_have_cent_exponent(self) -> None:
        ledger = WorkflowLedger("7")
        ledger.reserve("a", "2")
        snap = ledger.snapshot()
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertEqual(value, value.quantize(Decimal("0.01")))


class TestOverBudgetRefusal(_LedgerTestCase):
    def test_hold_beyond_cap_is_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.state_of("b"))
        self.assertSnapshot(ledger, "10", "6", "0", "4")
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertBalanced(ledger)

    def test_hold_exactly_filling_cap_is_allowed(self) -> None:
        ledger = WorkflowLedger("10")
        ledger.reserve("a", "10")
        self.assertSnapshot(ledger, "10", "10", "0", "0")
        self.assertBalanced(ledger)

    def test_hold_refused_when_settled_spend_consumes_budget(self) -> None:
        ledger = WorkflowLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5")
        self.assertSnapshot(ledger, "10", "5", "5", "0")
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_free_budget_too_small(self) -> None:
        ledger = WorkflowLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "5")  # free budget now 1.00
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
        self.assertEqual(ledger.state_of("a"), StepState.RESERVED)
        self.assertSnapshot(ledger, "10", "9", "0", "1")
        self.assertBalanced(ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "5")  # free budget now 1.00
        ledger.settle("a", "5.00")  # excess exactly 1.00 == free
        self.assertEqual(ledger.state_of("a"), StepState.SETTLED)
        self.assertSnapshot(ledger, "10", "5", "5", "0")
        self.assertBalanced(ledger)


class TestSettlementReconciliation(_LedgerTestCase):
    """Reconcile after every kind of step: below, exactly at, above hold,
    released, and still open."""

    def setUp(self) -> None:
        self.ledger = WorkflowLedger("100")
        self.ledger.reserve("below", "10.00")
        self.assertBalanced(self.ledger)
        self.ledger.reserve("at", "20.00")
        self.assertBalanced(self.ledger)
        self.ledger.reserve("above", "15.00")
        self.assertBalanced(self.ledger)
        self.ledger.reserve("released", "25.00")
        self.assertBalanced(self.ledger)
        self.ledger.reserve("open", "10.00")
        self.assertBalanced(self.ledger)
        # 80 held, 20 free

    def test_charged_below_hold_refunds_remainder(self) -> None:
        self.ledger.settle("below", "7.33")
        self.assertSnapshot(self.ledger, "100", "70", "7.33", "22.67")
        rec = self.ledger.reconcile()
        self.assertEqual(rec.excess_total, Decimal("0.00"))
        self.assertEqual(rec.released_total, Decimal("2.67"))
        self.assertBalanced(self.ledger)

    def test_charged_exactly_at_hold(self) -> None:
        self.ledger.settle("at", "20.00")
        self.assertSnapshot(self.ledger, "100", "60", "20.00", "20.00")
        rec = self.ledger.reconcile()
        self.assertEqual(rec.released_total, Decimal("0.00"))
        self.assertEqual(rec.excess_total, Decimal("0.00"))
        self.assertBalanced(self.ledger)

    def test_charged_above_hold_counts_excess(self) -> None:
        self.ledger.settle("above", "16.50")  # excess 1.50 from free 20.00
        self.assertSnapshot(self.ledger, "100", "65", "16.50", "18.50")
        rec = self.ledger.reconcile()
        self.assertEqual(rec.excess_total, Decimal("1.50"))
        self.assertEqual(rec.holds_total, Decimal("80.00"))
        self.assertEqual(rec.settled_total, Decimal("16.50"))
        self.assertBalanced(self.ledger)

    def test_released_step(self) -> None:
        self.ledger.release("released")
        self.assertSnapshot(self.ledger, "100", "55", "0", "45")
        self.assertEqual(self.ledger.state_of("released"), StepState.RELEASED)
        rec = self.ledger.reconcile()
        self.assertEqual(rec.released_total, Decimal("25.00"))
        self.assertBalanced(self.ledger)

    def test_still_open_step_counts_as_on_hold(self) -> None:
        rec = self.ledger.reconcile()
        self.assertEqual(rec.open_total, Decimal("80.00"))
        self.assertEqual(self.ledger.state_of("open"), StepState.RESERVED)
        self.assertBalanced(self.ledger)

    def test_all_kinds_together(self) -> None:
        self.ledger.settle("below", "7.33")
        self.assertBalanced(self.ledger)
        self.ledger.settle("at", "20.00")
        self.assertBalanced(self.ledger)
        self.ledger.settle("above", "16.50")
        self.assertBalanced(self.ledger)
        self.ledger.release("released")
        self.assertBalanced(self.ledger)
        rec = self.ledger.reconcile()
        self.assertEqual(rec.holds_total, Decimal("80.00"))
        self.assertEqual(rec.excess_total, Decimal("1.50"))
        self.assertEqual(rec.settled_total, Decimal("43.83"))
        self.assertEqual(rec.released_total, Decimal("27.67"))
        self.assertEqual(rec.open_total, Decimal("10.00"))
        self.assertSnapshot(self.ledger, "100", "10", "43.83", "46.17")


class TestPartialRefundsOnSettlement(_LedgerTestCase):
    def test_refund_is_hold_minus_actual(self) -> None:
        ledger = WorkflowLedger("50")
        ledger.reserve("a", "12.34")
        ledger.settle("a", "5.00")
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.released, Decimal("7.34"))
        self.assertEqual(entry.excess, Decimal("0.00"))
        self.assertSnapshot(ledger, "50", "0", "5.00", "45.00")
        self.assertBalanced(ledger)

    def test_zero_charge_releases_whole_hold(self) -> None:
        ledger = WorkflowLedger("50")
        ledger.reserve("a", "3")
        ledger.settle("a", "0")
        self.assertSnapshot(ledger, "50", "0", "0", "50")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("3.00"))
        self.assertBalanced(ledger)


class TestInvalidTransitions(_LedgerTestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowLedger("10")
        self.ledger.reserve("a", "2")

    def test_negative_hold_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("b", "-0.01")
        self.assertIsNone(self.ledger.state_of("b"))
        self.assertSnapshot(self.ledger, "10", "2", "0", "8")

    def test_negative_actual_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")
        self.assertEqual(self.ledger.state_of("a"), StepState.RESERVED)
        self.assertBalanced(self.ledger)

    def test_duplicate_reservation_rejected(self) -> None:
        with self.assertRaises(DuplicateStepError):
            self.ledger.reserve("a", "1")
        self.assertSnapshot(self.ledger, "10", "2", "0", "8")
        self.assertEqual(len(self.ledger.audit_log), 1)

    def test_duplicate_reservation_rejected_after_settlement(self) -> None:
        self.ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            self.ledger.reserve("a", "1")
        self.assertBalanced(self.ledger)

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("ghost", "1")
        self.assertSnapshot(self.ledger, "10", "2", "0", "8")

    def test_releasing_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("ghost")

    def test_settling_twice_rejected(self) -> None:
        self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")
        self.assertSnapshot(self.ledger, "10", "0", "1", "9")
        self.assertBalanced(self.ledger)

    def test_settling_released_step_rejected(self) -> None:
        self.ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("a")
        self.assertSnapshot(self.ledger, "10", "0", "0", "10")
        self.assertBalanced(self.ledger)

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("", "1")


class TestAuditLog(_LedgerTestCase):
    def test_entries_are_ordered_and_complete(self) -> None:
        ledger = WorkflowLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "5")
        ledger.settle("a", "6")  # excess 1
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount, Decimal("6.00"))
        self.assertEqual(log[2].excess, Decimal("1.00"))
        self.assertEqual(log[2].released, Decimal("0.00"))
        self.assertEqual(log[3].released, Decimal("5.00"))
        self.assertBalanced(ledger)

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowLedger("5")
        ledger.reserve("a", "5")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("zzz", "1")
        self.assertEqual(len(ledger.audit_log), 1)

    def test_audit_log_is_immutable_copy(self) -> None:
        ledger = WorkflowLedger("5")
        ledger.reserve("a", "1")
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> tuple:
            ledger = WorkflowLedger("30")
            ledger.reserve("x", "10.10")
            ledger.reserve("y", "9.90")
            ledger.settle("x", "10.30")
            return ledger.snapshot(), ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
