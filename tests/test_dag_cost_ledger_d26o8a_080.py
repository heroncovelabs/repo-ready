import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_080 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_half_up_rounding_to_cent(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("10"), Decimal("10.00"))

    def test_accepts_decimal_and_int(self) -> None:
        self.assertEqual(to_cents(Decimal("3.14159")), Decimal("3.14"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_rejects_float_bool_and_other_types(self) -> None:
        for bad in (0.1, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_empty_malformed_and_non_finite(self) -> None:
        for bad in ("", "   ", "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestCostLedgerBasics(unittest.TestCase):
    def test_new_ledger_snapshot(self) -> None:
        ledger = CostLedger("25")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("25.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("25.00"),
            ),
        )
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "25.00", "reserved": "0.00", "settled": "0.00", "available": "25.00"},
        )

    def test_reserve_updates_balances(self) -> None:
        ledger = CostLedger("25")
        snap = ledger.reserve("fetch", "10")
        self.assertEqual(snap.reserved_usd, Decimal("10.00"))
        self.assertEqual(snap.available_usd, Decimal("15.00"))
        self.assertEqual(ledger.reserve("build", "4.555").reserved_usd, Decimal("14.56"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("25")
        ledger.reserve("fetch", "10")
        remainder = ledger.settle("fetch", "7.25")
        self.assertEqual(remainder, Decimal("2.75"))
        self.assertEqual(ledger.released_usd, Decimal("2.75"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "25.00", "reserved": "0.00", "settled": "7.25", "available": "17.75"},
        )

    def test_full_refund_when_nothing_spent(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("noop", "3")
        self.assertEqual(ledger.settle("noop", "0"), Decimal("3.00"))
        self.assertEqual(ledger.available_usd, Decimal("5.00"))

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual(
            [entry.action for entry in ledger.audit_log], ["reserve", "settle"]
        )

    def test_cent_rounding_applies_to_actual_charge(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "0.50")
        self.assertEqual(ledger.settle("a", "0.004"), Decimal("0.50"))
        self.assertEqual(ledger.settled_usd, Decimal("0.00"))
        ledger.reserve("b", "0.50")
        self.assertEqual(ledger.settle("b", "0.005"), Decimal("0.49"))
        self.assertEqual(ledger.settled_usd, Decimal("0.01"))
        self.assertEqual(ledger.available_usd, Decimal("0.99"))


class TestOverBudgetRefusal(unittest.TestCase):
    def test_reserve_exceeding_cap_is_refused_and_state_unchanged(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.reserved_usd, Decimal("6.00"))
        self.assertEqual(ledger.available_usd, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reserve_exactly_cap_is_allowed(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_released_remainder_is_reusable(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_zero_cap_refuses_any_positive_hold(self) -> None:
        ledger = CostLedger("0")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.01")
        ledger.reserve("free", "0")
        self.assertEqual(ledger.reserved_usd, Decimal("0.00"))


class TestInvalidInputs(unittest.TestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")

    def test_negative_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.004")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")
        self.assertEqual(ledger.reserved_usd, Decimal("5.00"))

    def test_float_and_malformed_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in (1.5, True, "", "ten"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log, ())

    def test_empty_or_non_string_step_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", 3, None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.reserved_usd, Decimal("0.00"))

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_double_settle_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.settled_usd, Decimal("3.00"))
        self.assertEqual(ledger.released_usd, Decimal("1.00"))

    def test_actual_above_hold_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "4.01")
        self.assertEqual(ledger.reserved_usd, Decimal("4.00"))
        self.assertEqual(ledger.settled_usd, Decimal("0.00"))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_for_full_workflow(self) -> None:
        ledger = CostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "8")
        ledger.settle("fetch", "4.50")
        ledger.settle("build", "8")
        self.assertEqual(
            list(ledger.audit_log),
            [
                AuditEntry(1, "reserve", "fetch", Decimal("5.00")),
                AuditEntry(2, "reserve", "build", Decimal("8.00")),
                AuditEntry(3, "settle", "fetch", Decimal("4.50")),
                AuditEntry(4, "release", "fetch", Decimal("0.50")),
                AuditEntry(5, "settle", "build", Decimal("8.00")),
            ],
        )

    def test_refused_transitions_are_not_logged(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("zzz", "1")
        self.assertEqual([e.seq for e in ledger.audit_log], [1])


if __name__ == "__main__":
    unittest.main()
