import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_080 import (
    BalanceSnapshot,
    DagCostLedger,
    LedgerError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))

    def test_accepts_int_str_and_decimal(self) -> None:
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(" 0.5 "), Decimal("0.50"))
        self.assertEqual(to_cents(Decimal("7.1")), Decimal("7.10"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (0.1, True):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative_nonfinite_and_malformed(self) -> None:
        for bad in ("-0.01", "NaN", "Infinity", "abc", "", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = DagCostLedger("10.00")
        self.assertEqual(ledger.reserve("extract", "4.00"), Decimal("4.00"))
        self.assertEqual(ledger.available_usd, Decimal("6.00"))
        refund = ledger.settle("extract", "2.505")
        self.assertEqual(refund, Decimal("1.49"))
        self.assertEqual(ledger.settled_usd, Decimal("2.51"))
        self.assertEqual(ledger.reserved_usd, Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("1.49"))
        self.assertEqual(ledger.available_usd, Decimal("7.49"))

    def test_full_charge_gives_no_refund(self) -> None:
        ledger = DagCostLedger("5")
        ledger.reserve("a", "1.25")
        self.assertEqual(ledger.settle("a", "1.25"), Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log), 2)

    def test_zero_charge_releases_whole_hold(self) -> None:
        ledger = DagCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "0"), Decimal("2.00"))
        self.assertEqual(ledger.available_usd, Decimal("5.00"))

    def test_reserving_exact_remaining_budget_is_allowed(self) -> None:
        ledger = DagCostLedger("3.00")
        ledger.reserve("a", "3.00")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_over_budget_reservation_refused(self) -> None:
        ledger = DagCostLedger("3.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.reserved_usd, Decimal("2.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charge_above_hold_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.reserved_usd, Decimal("1.00"))

    def test_duplicate_reservation_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserving_settled_step_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "0")

    def test_double_settle_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0.50")

    def test_negative_and_malformed_amounts_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")
        with self.assertRaises(LedgerError):
            DagCostLedger("-5")
        self.assertEqual(ledger.audit_log, ())


class TestSnapshotAndAudit(unittest.TestCase):
    def test_snapshot_fields(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "3.10")
        snap = ledger.snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("3.10"),
                available_usd=Decimal("6.90"),
            ),
        )
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "3.10", "available": "6.90"},
        )

    def test_audit_log_is_ordered(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "3")
        entries = [(e.seq, e.action, e.step, e.amount_usd) for e in ledger.audit_log]
        self.assertEqual(
            entries,
            [
                (1, "reserve", "a", Decimal("4.00")),
                (2, "settle", "a", Decimal("3.00")),
                (3, "release", "a", Decimal("1.00")),
            ],
        )

    def test_step_names_are_stripped(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve(" a ", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.audit_log[0].step, "a")


if __name__ == "__main__":
    unittest.main()
