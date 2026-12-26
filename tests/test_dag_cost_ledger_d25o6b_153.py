import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_153 import (
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005", "x"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004", "x"), Decimal("1.00"))
        self.assertEqual(to_cents(3, "x"), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.1") + Decimal("0.2"), "x"), Decimal("0.30"))

    def test_rejects_float_bool_and_garbage(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity", ""):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad, "x")


class TestReserveAndSettle(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10.00")

    def test_initial_snapshot(self) -> None:
        snap = self.ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap": "10.00",
            "reserved": "0.00",
            "settled": "0.00",
            "released": "0.00",
            "available": "10.00",
        })

    def test_reserve_reduces_available(self) -> None:
        self.ledger.reserve("build", "4.25")
        snap = self.ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("4.25"))
        self.assertEqual(snap.available, Decimal("5.75"))

    def test_settle_with_partial_refund_releases_remainder(self) -> None:
        self.ledger.reserve("build", "4.00")
        record = self.ledger.settle("build", "2.50")
        self.assertEqual(record.status, "settled")
        self.assertEqual(record.actual, Decimal("2.50"))
        self.assertEqual(record.released, Decimal("1.50"))
        snap = self.ledger.snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap": "10.00",
            "reserved": "0.00",
            "settled": "2.50",
            "released": "1.50",
            "available": "7.50",
        })

    def test_settle_at_zero_refunds_full_hold(self) -> None:
        self.ledger.reserve("lint", "3.00")
        record = self.ledger.settle("lint", "0")
        self.assertEqual(record.released, Decimal("3.00"))
        self.assertEqual(self.ledger.snapshot().available, Decimal("10.00"))

    def test_settle_exact_hold_releases_nothing(self) -> None:
        self.ledger.reserve("test", "1.00")
        record = self.ledger.settle("test", "1.00")
        self.assertEqual(record.released, Decimal("0.00"))
        self.assertEqual(self.ledger.snapshot().settled, Decimal("1.00"))

    def test_cent_rounding_applies_to_actual(self) -> None:
        self.ledger.reserve("deploy", "1.00")
        record = self.ledger.settle("deploy", "0.005")
        self.assertEqual(record.actual, Decimal("0.01"))
        self.assertEqual(record.released, Decimal("0.99"))

    def test_cent_rounding_applies_to_reservation(self) -> None:
        record = self.ledger.reserve("parse", "2.345")
        self.assertEqual(record.hold, Decimal("2.35"))
        self.assertEqual(self.ledger.snapshot().reserved, Decimal("2.35"))
        self.assertEqual(self.ledger.available(), Decimal("7.65"))

    def test_exact_cap_reservation_is_allowed(self) -> None:
        self.ledger.reserve("all", "10.00")
        self.assertEqual(self.ledger.available(), Decimal("0.00"))

    def test_audit_log_is_ordered(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.ledger.reserve("b", "2.00")
        self.ledger.settle("a", "0.40")
        log = self.ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a"])
        self.assertEqual([e.amount for e in log], [Decimal("1.00"), Decimal("2.00"), Decimal("0.40")])
        self.assertEqual(
            [e.available_after for e in log],
            [Decimal("9.00"), Decimal("7.00"), Decimal("7.60")],
        )

    def test_rejected_operations_leave_no_trace(self) -> None:
        self.ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            self.ledger.reserve("a", "1.00")
        self.assertEqual(len(self.ledger.audit_log), 1)
        self.assertEqual(self.ledger.snapshot().reserved, Decimal("1.00"))

    def test_step_lookup(self) -> None:
        self.assertIsNone(self.ledger.step("missing"))
        self.ledger.reserve("a", "2.00")
        self.assertEqual(self.ledger.step("a").hold, Decimal("2.00"))
        self.assertEqual(self.ledger.step("a").status, "reserved")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        self.assertIsNone(ledger.step("b"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.step("a").status, "reserved")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))


class TestInvalidInputs(unittest.TestCase):
    def test_bad_cap(self) -> None:
        for bad in ("-0.01", "abc", 1.5, None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                WorkflowCostLedger(bad)

    def test_zero_cap_is_allowed(self) -> None:
        self.assertEqual(WorkflowCostLedger(0).snapshot().available, Decimal("0.00"))

    def test_negative_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_bad_step_ids_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")

    def test_float_amount_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_settle_unreserved_step(self) -> None:
        with self.assertRaises(UnknownStepError):
            self.ledger.settle("ghost", "1.00")
        self.assertEqual(self.ledger.audit_log, ())

    def test_settle_twice_refused(self) -> None:
        self.ledger.reserve("a", "2.00")
        self.ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1.00")
        self.assertEqual(self.ledger.snapshot().settled, Decimal("1.00"))

    def test_reserve_after_settle_is_duplicate(self) -> None:
        self.ledger.reserve("a", "2.00")
        self.ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            self.ledger.reserve("a", "1.00")

    def test_negative_actual_refused(self) -> None:
        self.ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1.00")
        self.assertEqual(self.ledger.step("a").status, "reserved")

    def test_all_errors_are_ledger_errors(self) -> None:
        for exc in (OverBudgetError, DuplicateReservationError, UnknownStepError, InvalidTransitionError):
            self.assertTrue(issubclass(exc, LedgerError))


if __name__ == "__main__":
    unittest.main()
