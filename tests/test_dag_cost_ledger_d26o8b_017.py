import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_017 import (
    BudgetExceededError,
    CostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    UnknownStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("2.345")), Decimal("2.35"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("", "abc", "-0.01", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestCostLedgerBasics(unittest.TestCase):
    def test_new_ledger_snapshot(self) -> None:
        snap = CostLedger("10").snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap_usd": "10.00",
            "reserved_usd": "0.00",
            "settled_usd": "0.00",
            "available_usd": "10.00",
        })

    def test_invalid_cap_raises(self) -> None:
        for bad in ("-1", "x", 2.0):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                CostLedger(bad)

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        ledger.reserve("train", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("1.00"))
        refund = ledger.settle("fetch", "3.25")
        self.assertEqual(refund, Decimal("0.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("5.00"))
        self.assertEqual(snap.settled, Decimal("3.25"))
        self.assertEqual(snap.available, Decimal("1.75"))
        self.assertEqual(ledger.state_of("fetch"), "settled")

    def test_settle_at_exact_hold_refunds_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "1.00")
        self.assertEqual(ledger.settle("a", "0.504"), Decimal("0.50"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.50"))

    def test_release_refunds_full_hold(self) -> None:
        ledger = CostLedger("3")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("3.00"))
        self.assertEqual(ledger.state_of("a"), "released")

    def test_state_of_unknown_step_is_none(self) -> None:
        self.assertIsNone(CostLedger("1").state_of("nope"))

    def test_step_id_is_stripped(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve(" a ", "1")
        self.assertEqual(ledger.state_of("a"), "reserved")


class TestBudgetRefusal(unittest.TestCase):
    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertIsNone(ledger.state_of("b"))
        self.assertEqual(ledger.snapshot().available, Decimal("4.00"))

    def test_reserve_exactly_cap_is_allowed(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_plus_reserved_counts_against_cap(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "1")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "9.01")
        ledger.reserve("b", "9")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_hold_frees_budget(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        ledger.release("a")
        ledger.reserve("b", "5")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.state_of("a"), "reserved")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))


class TestInvalidInputsAndTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.01")
        self.assertEqual(ledger.state_of("a"), "reserved")

    def test_float_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.1)

    def test_empty_or_non_string_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("   ", "1")
        with self.assertRaises(TypeError):
            ledger.reserve(7, "1")  # type: ignore[arg-type]

    def test_duplicate_reservation_rejected_in_any_state(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1")

    def test_releasing_unreserved_step_rejected(self) -> None:
        with self.assertRaises(UnknownStepError):
            CostLedger("10").release("ghost")

    def test_double_settle_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_settle_after_release_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_errors_share_base_class(self) -> None:
        for error in (BudgetExceededError, DuplicateStepError, UnknownStepError, InvalidTransitionError):
            self.assertTrue(issubclass(error, LedgerError))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_with_refund(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "1.50")
        ledger.reserve("b", "2")
        ledger.release("b")
        log = [(e.sequence, e.action, e.step_id, e.amount) for e in ledger.audit_log]
        self.assertEqual(
            log,
            [
                (1, "reserve", "a", Decimal("4.00")),
                (2, "settle", "a", Decimal("1.50")),
                (3, "refund", "a", Decimal("2.50")),
                (4, "reserve", "b", Decimal("2.00")),
                (5, "release", "b", Decimal("2.00")),
            ],
        )

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = CostLedger("1")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log, ())

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = CostLedger("7.10")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "3.333")
            return ledger.snapshot().as_dict()

        self.assertEqual(run(), run())
        self.assertEqual(run()["settled_usd"], "3.33")
        self.assertEqual(run()["available_usd"], "3.77")


if __name__ == "__main__":
    unittest.main()
