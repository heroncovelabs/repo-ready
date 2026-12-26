import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_129 import (
    BalanceSnapshot,
    DagCostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
)


class CapAndSnapshotTests(unittest.TestCase):
    def test_new_ledger_snapshot(self) -> None:
        ledger = DagCostLedger("10")
        snap = ledger.snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("10.00"),
            ),
        )
        self.assertEqual(
            snap.to_dict(),
            {
                "cap_usd": "10.00",
                "reserved_usd": "0.00",
                "settled_usd": "0.00",
                "available_usd": "10.00",
            },
        )

    def test_cap_accepts_int_str_and_decimal(self) -> None:
        self.assertEqual(DagCostLedger(5).cap_usd, Decimal("5.00"))
        self.assertEqual(DagCostLedger("5.5").cap_usd, Decimal("5.50"))
        self.assertEqual(DagCostLedger(Decimal("5")).cap_usd, Decimal("5.00"))

    def test_zero_cap_allowed(self) -> None:
        self.assertEqual(DagCostLedger(0).available_usd, Decimal("0.00"))

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            DagCostLedger("-1")

    def test_float_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            DagCostLedger(1.5)  # type: ignore[arg-type]

    def test_bool_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            DagCostLedger(True)  # type: ignore[arg-type]

    def test_nan_and_garbage_rejected(self) -> None:
        for bad in ("NaN", "Infinity", "abc", ""):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                DagCostLedger(bad)

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(LedgerError, ValueError))
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))
        self.assertTrue(issubclass(DuplicateReservationError, LedgerError))
        self.assertTrue(issubclass(UnreservedStepError, LedgerError))
        self.assertTrue(issubclass(OverBudgetError, LedgerError))


class RoundingTests(unittest.TestCase):
    def test_reserve_rounds_half_up_to_cents(self) -> None:
        ledger = DagCostLedger("100")
        self.assertEqual(ledger.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(ledger.reserve("b", "1.004"), Decimal("1.00"))
        self.assertEqual(ledger.reserve("c", Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(ledger.reserved_usd, Decimal("2.14"))

    def test_sub_cent_negative_rejected_before_rounding(self) -> None:
        with self.assertRaises(InvalidAmountError):
            DagCostLedger("1").reserve("a", "-0.004")

    def test_settle_rounds_half_up(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.00")
        self.assertEqual(ledger.settle("a", "1.555"), Decimal("1.56"))
        self.assertEqual(ledger.settled_usd, Decimal("1.56"))
        self.assertEqual(ledger.released_usd, Decimal("0.44"))
        self.assertEqual(ledger.available_usd, Decimal("8.44"))

    def test_amounts_exact_no_float_drift(self) -> None:
        ledger = DagCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.reserved_usd, Decimal("1.00"))
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_float_amount_rejected(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", True)  # type: ignore[arg-type]
        self.assertEqual(ledger.audit_log, ())

    def test_negative_and_nonfinite_amounts_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        for bad in ("-1", "NaN", "Infinity", "x"):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve("b", bad)
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.01")
        self.assertEqual(ledger.reserved_usd, Decimal("1.00"))


class ReservationTests(unittest.TestCase):
    def test_reserve_tracks_holds_sorted(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("b", "2")
        ledger.reserve("a", "3")
        self.assertEqual(list(ledger.holds), ["a", "b"])
        self.assertEqual(ledger.holds["a"], Decimal("3.00"))
        self.assertEqual(ledger.reserved_usd, Decimal("5.00"))
        self.assertEqual(ledger.available_usd, Decimal("5.00"))

    def test_zero_reservation_allowed(self) -> None:
        ledger = DagCostLedger("1")
        self.assertEqual(ledger.reserve("a", "0"), Decimal("0.00"))

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.reserved_usd, Decimal("1.00"))

    def test_duplicate_after_settlement_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_duplicate_after_release_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_blank_step_id_rejected(self) -> None:
        ledger = DagCostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]


class OverBudgetTests(unittest.TestCase):
    def test_reserve_exactly_cap_allowed(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_over_budget_reservation_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertNotIn("b", ledger.holds)
        self.assertEqual(ledger.reserved_usd, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_over_budget_counts_settled_spend(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(list(ledger.holds), ["a"])
        self.assertEqual(ledger.settled_usd, Decimal("0.00"))

    def test_reserve_zero_cap_refused(self) -> None:
        with self.assertRaises(OverBudgetError):
            DagCostLedger("0").reserve("a", "0.01")


class SettlementTests(unittest.TestCase):
    def test_full_settlement_no_refund(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", "3"), Decimal("3.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual(ledger.reserved_usd, Decimal("0.00"))
        self.assertEqual(ledger.settled_usd, Decimal("3.00"))
        self.assertEqual(ledger.available_usd, Decimal("7.00"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "1.25")
        self.assertEqual(ledger.settled_usd, Decimal("1.25"))
        self.assertEqual(ledger.released_usd, Decimal("3.75"))
        self.assertEqual(ledger.reserved_usd, Decimal("0.00"))
        self.assertEqual(ledger.available_usd, Decimal("8.75"))

    def test_zero_settlement_releases_whole_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "0")
        self.assertEqual(ledger.released_usd, Decimal("4.00"))
        self.assertEqual(ledger.available_usd, Decimal("10.00"))

    def test_release_without_settlement(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), Decimal("4.00"))
        self.assertEqual(ledger.released_usd, Decimal("4.00"))
        self.assertEqual(ledger.settled_usd, Decimal("0.00"))
        self.assertEqual(ledger.available_usd, Decimal("10.00"))

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("missing", "1")

    def test_double_settle_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.settled_usd, Decimal("1.00"))

    def test_settle_after_release_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "0")

    def test_release_unreserved_step_rejected(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.release("missing")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")


class AuditLogTests(unittest.TestCase):
    def test_audit_log_ordered_and_deterministic(self) -> None:
        def run() -> tuple:
            ledger = DagCostLedger("10")
            ledger.reserve("a", "5")
            ledger.reserve("b", "2")
            ledger.settle("a", "1.50")
            ledger.release("b")
            return ledger.audit_log

        first = run()
        self.assertEqual(first, run())
        self.assertEqual([e.seq for e in first], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id) for e in first],
            [
                ("reserve", "a"),
                ("reserve", "b"),
                ("settle", "a"),
                ("release", "a"),
                ("release", "b"),
            ],
        )
        self.assertEqual(first[2].amount_usd, Decimal("1.50"))
        self.assertEqual(first[3].amount_usd, Decimal("3.50"))
        self.assertEqual(first[-1].available_after_usd, Decimal("8.50"))

    def test_audit_entries_record_available_after(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.audit_log[0].available_after_usd, Decimal("6.00"))

    def test_rejected_operations_leave_no_log_entry(self) -> None:
        ledger = DagCostLedger("1")
        ledger.reserve("a", "1")
        for call in (
            lambda: ledger.reserve("a", "0"),
            lambda: ledger.reserve("b", "0.01"),
            lambda: ledger.settle("zzz", "0"),
            lambda: ledger.settle("a", "2"),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(len(ledger.audit_log), 1)

    def test_audit_log_is_immutable_tuple(self) -> None:
        ledger = DagCostLedger("1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
