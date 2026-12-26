import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_117 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
)


class TestCreation(unittest.TestCase):
    def test_cap_is_quantized_to_cents(self) -> None:
        ledger = CostLedger("10.005")
        self.assertEqual(ledger.cap_usd, Decimal("10.01"))

    def test_initial_snapshot(self) -> None:
        ledger = CostLedger(50)
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("50.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("50.00"),
            ),
        )
        self.assertEqual(ledger.audit_log(), ())

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("-0.01")

    def test_rejects_float_and_bool(self) -> None:
        for bad in (10.0, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger(bad)

    def test_rejects_malformed_and_non_finite(self) -> None:
        for bad in ("", "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger(bad)

    def test_errors_are_value_errors(self) -> None:
        for cls in (OverBudgetError, DuplicateStepError, UnreservedStepError, InvalidTransitionError):
            self.assertTrue(issubclass(cls, LedgerError))
            self.assertTrue(issubclass(cls, ValueError))


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        snap = ledger.reserve("fetch", "4.00")
        self.assertEqual(snap.reserved_usd, Decimal("4.00"))
        self.assertEqual(snap.available_usd, Decimal("6.00"))

        snap = ledger.settle("fetch", "2.75")
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.75"))
        self.assertEqual(snap.available_usd, Decimal("7.25"))
        self.assertEqual(ledger.released_usd, Decimal("1.25"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_settle_zero_releases_whole_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.settle("a", 0)
        self.assertEqual(snap.settled_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("5.00"))
        self.assertEqual(ledger.released_usd, Decimal("3.00"))

    def test_exact_cent_rounding_half_up(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "0.005")
        self.assertEqual(ledger.reserved_usd, Decimal("0.01"))
        ledger.settle("a", "0.004")
        self.assertEqual(ledger.settled_usd, Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.01"))
        self.assertEqual(ledger.available_usd, Decimal("1.00"))

    def test_exact_sums_without_float_drift(self) -> None:
        ledger = CostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.reserved_usd, Decimal("1.00"))
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_exact_cap_can_be_reserved(self) -> None:
        ledger = CostLedger("3.00")
        ledger.reserve("a", "3.00")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "1")
        self.assertEqual(
            ledger.audit_log(),
            (
                AuditEntry(1, "reserve", "a", Decimal("4.00")),
                AuditEntry(2, "reserve", "b", Decimal("3.00")),
                AuditEntry(3, "settle", "a", Decimal("1.00")),
                AuditEntry(4, "release", "a", Decimal("3.00")),
            ),
        )

    def test_step_id_is_stripped(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("  a  ", "1")
        ledger.settle("a", "1")
        self.assertEqual(ledger.settled_usd, Decimal("1.00"))

    def test_snapshot_as_dict(self) -> None:
        ledger = CostLedger("2")
        ledger.reserve("a", "0.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap_usd": "2.00",
                "reserved_usd": "0.50",
                "settled_usd": "0.00",
                "available_usd": "1.50",
            },
        )

    def test_snapshot_is_frozen(self) -> None:
        snap = CostLedger("1").snapshot()
        with self.assertRaises(FrozenInstanceError):
            snap.cap_usd = Decimal("2")  # type: ignore[misc]


class TestRefusals(unittest.TestCase):
    def test_over_budget_reservation_refused_and_unchanged(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_settled_spend_counts_against_budget(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "9")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.reserved_usd, Decimal("2.00"))
        self.assertEqual(ledger.settled_usd, Decimal("0.00"))

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_reserving_settled_step_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.settled_usd, Decimal("1.00"))

    def test_negative_and_malformed_amounts_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in ("-1", -0.5, 2.5, "x", "NaN", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        ledger.reserve("a", "1")
        for bad in ("-0.01", 1.0, "inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.settle("a", bad)
        self.assertEqual(ledger.audit_log()[0].action, "reserve")
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_empty_or_non_string_step_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]


class TestReconcile(unittest.TestCase):
    def test_reconcile_after_mixed_flow(self) -> None:
        ledger = CostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "6.50")
        ledger.settle("a", "4.99")
        snap = ledger.reconcile()
        self.assertEqual(snap.reserved_usd, Decimal("6.50"))
        self.assertEqual(snap.settled_usd, Decimal("4.99"))
        self.assertEqual(snap.available_usd, Decimal("8.51"))
        self.assertEqual(ledger.released_usd, Decimal("0.01"))

    def test_reconcile_empty_ledger(self) -> None:
        self.assertEqual(CostLedger("1").reconcile().available_usd, Decimal("1.00"))


if __name__ == "__main__":
    unittest.main()
