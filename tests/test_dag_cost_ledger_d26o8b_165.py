import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_165 import (
    BudgetExceededError,
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    LedgerError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("0.125"), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_bad_values(self) -> None:
        bad_values = [0.1, True, None, "", "abc", "-0.01", "NaN", "Infinity", "1e400"]
        for bad in bad_values:
            with self.subTest(value=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad)


class TestCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        snap = CostLedger("10").snapshot()
        self.assertEqual(snap.cap_usd, Decimal("10.00"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "4.00"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("4.00"))
        self.assertEqual(snap.available_usd, Decimal("6.00"))

        result = ledger.settle("fetch", "2.50")
        self.assertEqual(result.reserved_usd, Decimal("4.00"))
        self.assertEqual(result.charged_usd, Decimal("2.50"))
        self.assertEqual(result.released_usd, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.50"))
        self.assertEqual(snap.available_usd, Decimal("7.50"))
        self.assertEqual(ledger.released_usd, Decimal("1.50"))

    def test_settle_at_exact_hold_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        result = ledger.settle("a", "5")
        self.assertEqual(result.released_usd, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_cent_rounding_applied_to_hold_and_charge(self) -> None:
        ledger = CostLedger("1.00")
        self.assertEqual(ledger.reserve("a", "0.345"), Decimal("0.35"))
        result = ledger.settle("a", "0.335")
        self.assertEqual(result.charged_usd, Decimal("0.34"))
        self.assertEqual(result.released_usd, Decimal("0.01"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.66"))

    def test_multi_step_totals(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.10")
        ledger.reserve("b", "2.20")
        ledger.settle("a", "1.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("2.20"))
        self.assertEqual(snap.settled_usd, Decimal("1.00"))
        self.assertEqual(snap.available_usd, Decimal("6.80"))

    def test_over_budget_reservation_refused_without_change(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "9.99")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "0.02")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.01"))
        self.assertEqual(len(ledger.audit_log), 2)
        ledger.reserve("b", "0.01")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_actual_above_hold_refused_and_hold_kept(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("0.00"))

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_or_twice_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "0")

    def test_invalid_inputs_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            CostLedger(-1)
        ledger = CostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", -0.5)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("", "1")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("   ", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("1.00"))

    def test_errors_share_base_class(self) -> None:
        for error in (BudgetExceededError, DuplicateReservationError, UnreservedStepError, InvalidAmountError):
            self.assertTrue(issubclass(error, LedgerError))

    def test_audit_log_ordered_and_only_successes(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "7")
        ledger.settle("a", "3")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3])
        self.assertEqual([e.action for e in log], ["open", "reserve", "settle"])
        self.assertEqual([e.step_id for e in log], [None, "a", "a"])
        self.assertEqual([e.available_after for e in log], [Decimal("10.00"), Decimal("6.00"), Decimal("7.00")])


if __name__ == "__main__":
    unittest.main()
