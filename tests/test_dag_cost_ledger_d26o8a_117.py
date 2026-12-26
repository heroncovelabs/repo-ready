import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_117 import (
    DuplicateStepError,
    InvalidTransitionError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))

    def test_rejects_bad_values(self) -> None:
        for bad in (1.5, True, None, "", "  ", "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestLedgerBasics(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.audit_log, ())

    def test_invalid_cap_raises(self) -> None:
        for bad in ("-1", 1.0, "x", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                WorkflowCostLedger(bad)

    def test_zero_cap_allowed(self) -> None:
        self.assertEqual(WorkflowCostLedger(0).snapshot().available, Decimal("0.00"))

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        ledger.reserve("build", "3.00")
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (Decimal("7.00"), Decimal("0.00"), Decimal("3.00")))

        done = ledger.settle("fetch", "2.50")
        self.assertEqual(done.state, "settled")
        self.assertEqual(done.settled, Decimal("2.50"))
        self.assertEqual(done.released, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (Decimal("3.00"), Decimal("2.50"), Decimal("4.50")))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        done = ledger.release("a")
        self.assertEqual(done.state, "released")
        self.assertEqual(done.released, Decimal("5.00"))
        self.assertIsNone(done.settled)
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (Decimal("0.00"), Decimal("0.00"), Decimal("5.00")))

    def test_settle_at_zero_refunds_everything(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        done = ledger.settle("a", 0)
        self.assertEqual(done.settled, Decimal("0.00"))
        self.assertEqual(done.released, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_settle_exact_hold_refunds_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        done = ledger.settle("a", "2")
        self.assertEqual(done.released, Decimal("0.00"))

    def test_cent_rounding_on_settle(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "0.555")
        done = ledger.settle("a", "0.554")
        self.assertEqual(done.reserved, Decimal("0.56"))
        self.assertEqual(done.settled, Decimal("0.55"))
        self.assertEqual(done.released, Decimal("0.01"))

    def test_exact_decimal_no_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_reserving_exact_remaining_budget_allowed(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reserve_beyond_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "9")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.hold("a").state, "reserved")

    def test_refused_operations_leave_ledger_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "100")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.01")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")
        with self.assertRaises(UnreservedStepError):
            ledger.hold("ghost")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_then_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0")

    def test_blank_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_with_exact_fields(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "1.25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount, Decimal("1.25"))
        self.assertEqual(log[2].refunded, Decimal("2.75"))
        self.assertEqual(log[3].refunded, Decimal("3.00"))
        self.assertEqual([e.available_after for e in log],
                         [Decimal("6.00"), Decimal("3.00"), Decimal("5.75"), Decimal("8.75")])

    def test_snapshot_is_deterministic(self) -> None:
        def build() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "1.111")
            ledger.settle("a", "0.333")
            return ledger

        self.assertEqual(build().snapshot(), build().snapshot())
        self.assertEqual(build().audit_log, build().audit_log)


if __name__ == "__main__":
    unittest.main()
