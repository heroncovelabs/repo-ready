import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_105 import (
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    parse_amount,
)


class TestParseAmount(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(parse_amount("10.005"), Decimal("10.01"))
        self.assertEqual(parse_amount("0.005"), Decimal("0.01"))
        self.assertEqual(parse_amount("12.344"), Decimal("12.34"))
        self.assertEqual(parse_amount(" 7 "), Decimal("7.00"))
        self.assertEqual(parse_amount(3), Decimal("3.00"))
        self.assertEqual(parse_amount(Decimal("2.5")), Decimal("2.50"))

    def test_rejects_floats_bools_and_other_types(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                parse_amount(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("", "abc", "1,00", "-0.01", "NaN", "Infinity", "1e400"):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                parse_amount(bad)

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(parse_amount("0"), Decimal("0.00"))

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestReserveAndSnapshot(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("100")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "100.00", "reserved": "0.00", "settled": "0.00", "available": "100.00"},
        )

    def test_reserve_reduces_available(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        self.assertEqual(ledger.reserve("fetch", "30.00"), Decimal("30.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("30.00"))
        self.assertEqual(snap.available, Decimal("70.00"))
        self.assertEqual(ledger.holds, {"fetch": Decimal("30.00")})

    def test_reserve_rounds_to_cents(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        self.assertEqual(ledger.reserve("a", "0.333"), Decimal("0.33"))
        self.assertEqual(ledger.available, Decimal("0.67"))

    def test_exact_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_over_budget_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("60.00"))
        self.assertNotIn("b", ledger.holds)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve(" a ", "5")

    def test_reserve_after_settle_or_release_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "10")
        ledger.reserve("b", "10")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("b", "1")

    def test_negative_and_malformed_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 2.5)
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("   ", "1")
        self.assertEqual(ledger.snapshot().available, Decimal("100.00"))

    def test_invalid_cap_refused(self) -> None:
        for bad in ("-5", "abc", 10.0):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                WorkflowCostLedger(bad)


class TestSettleAndRelease(unittest.TestCase):
    def test_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "30.00")
        released = ledger.settle("build", "12.345")
        self.assertEqual(released, Decimal("17.65"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("12.35"))
        self.assertEqual(snap.available, Decimal("87.65"))
        self.assertEqual(ledger.released_total, Decimal("17.65"))

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.settle("a", "4"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("4.00"))

    def test_settle_above_hold_within_cap(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "8"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("12.00"))

    def test_settle_above_hold_beyond_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.holds["a"], Decimal("10.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_settle_negative_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1")
        self.assertIn("a", ledger.holds)

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6.50")
        self.assertEqual(ledger.release("a"), Decimal("6.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(ledger.released_total, Decimal("6.50"))

    def test_release_unreserved_or_twice_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_settled_step_cannot_be_released(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_multi_step_workflow_totals(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("extract", "40.00")
        ledger.reserve("transform", "35.00")
        ledger.settle("extract", "33.33")
        ledger.release("transform")
        ledger.reserve("load", "60.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("60.00"))
        self.assertEqual(snap.settled, Decimal("33.33"))
        self.assertEqual(snap.available, Decimal("6.67"))
        self.assertEqual(ledger.released_total, Decimal("41.67"))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        ledger.settle("a", "25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step for e in log], ["a", "b", "a", "b"])
        self.assertEqual([e.amount for e in log], [Decimal("30.00"), Decimal("20.00"), Decimal("25.00"), Decimal("20.00")])
        self.assertEqual(
            [e.available for e in log],
            [Decimal("70.00"), Decimal("50.00"), Decimal("55.00"), Decimal("75.00")],
        )

    def test_refused_actions_not_logged(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "11")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_snapshot_is_deterministic(self) -> None:
        first = WorkflowCostLedger("5")
        second = WorkflowCostLedger("5")
        for ledger in (first, second):
            ledger.reserve("x", "1.11")
            ledger.settle("x", "0.5")
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)


if __name__ == "__main__":
    unittest.main()
