import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_105 import (
    CostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("abc", "", "-0.01", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)

    def test_rejects_too_large(self) -> None:
        with self.assertRaises(ValueError):
            to_cents("1e40")


class TestCostLedgerBasics(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("10")
        snap = ledger.snapshot()
        self.assertEqual(snap.as_dict(), {"cap": "10.00", "reserved": "0.00", "settled": "0.00", "available": "10.00"})

    def test_invalid_cap_raises(self) -> None:
        for bad in ("-1", "x", 2.5):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                CostLedger(bad)

    def test_reserve_and_snapshot(self) -> None:
        ledger = CostLedger("10.00")
        hold = ledger.reserve("fetch", "3.333")
        self.assertEqual(hold.reserved_usd, Decimal("3.33"))
        self.assertEqual(hold.status, "reserved")
        self.assertIsNone(hold.settled_usd)
        self.assertEqual(ledger.snapshot().as_dict(), {"cap": "10.00", "reserved": "3.33", "settled": "0.00", "available": "6.67"})

    def test_step_name_is_stripped(self) -> None:
        ledger = CostLedger("5")
        self.assertEqual(ledger.reserve("  build ", "1").step, "build")
        self.assertEqual(ledger.hold("build").reserved_usd, Decimal("1.00"))

    def test_blank_or_non_string_step_raises(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(ValueError):
            ledger.reserve("   ", "1")
        with self.assertRaises(TypeError):
            ledger.reserve(7, "1")  # type: ignore[arg-type]

    def test_reserve_exactly_available_is_allowed(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_zero_reservation_allowed(self) -> None:
        ledger = CostLedger("5.00")
        self.assertEqual(ledger.reserve("free", "0").reserved_usd, Decimal("0.00"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settle(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("llm", "4.00")
        settled = ledger.settle("llm", "2.50")
        self.assertEqual(settled.settled_usd, Decimal("2.50"))
        self.assertEqual(settled.released_usd, Decimal("1.50"))
        self.assertEqual(settled.status, "settled")
        self.assertEqual(ledger.snapshot().as_dict(), {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"})

    def test_settle_at_zero_releases_full_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("step", "4.00")
        settled = ledger.settle("step", "0")
        self.assertEqual(settled.released_usd, Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("10.00"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("step", "4.00")
        settled = ledger.settle("step", "4.00")
        self.assertEqual(settled.released_usd, Decimal("0.00"))

    def test_cent_rounding_on_settle(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("step", "1.00")
        settled = ledger.settle("step", "0.555")
        self.assertEqual(settled.settled_usd, Decimal("0.56"))
        self.assertEqual(settled.released_usd, Decimal("0.44"))

    def test_settled_frees_budget_for_later_steps(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settle_over_hold_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("step", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("step", "2.01")
        self.assertEqual(ledger.hold("step").status, "reserved")

    def test_settle_negative_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("step", "2.00")
        with self.assertRaises(ValueError):
            ledger.settle("step", "-1")


class TestRefusals(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("3.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "9.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")

    def test_negative_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")

    def test_duplicate_after_settle_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "0.50")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1.00")
        with self.assertRaises(UnknownStepError):
            ledger.hold("ghost")

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")

    def test_all_errors_are_ledger_errors(self) -> None:
        for cls in (OverBudgetError, DuplicateStepError, UnknownStepError, InvalidTransitionError):
            self.assertTrue(issubclass(cls, LedgerError))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "2.50")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3])
        self.assertEqual([(e.action, e.step) for e in log], [("reserve", "a"), ("reserve", "b"), ("settle", "a")])
        self.assertEqual(log[2].amount_usd, Decimal("2.50"))
        self.assertEqual(log[2].released_usd, Decimal("1.50"))
        self.assertEqual(log[0].released_usd, Decimal("0.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log, ())

    def test_deterministic_across_identical_runs(self) -> None:
        def run() -> tuple:
            ledger = CostLedger("9.99")
            ledger.reserve("x", "3.33")
            ledger.settle("x", "1.11")
            return ledger.audit_log, ledger.snapshot().as_dict()

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
