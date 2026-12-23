import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_b11 import CostLedger, LedgerError, to_cents


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_whole_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = CostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        for bad in (0.1, True, "abc", "NaN", "Infinity", None):
            with self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        snap = ledger.settle("fetch", "2.755")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.76"))
        self.assertEqual(snap.available, Decimal("7.24"))
        self.assertEqual(ledger.released_total, Decimal("1.24"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.24"))

    def test_release_returns_full_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.released_total, Decimal("3.00"))
        self.assertEqual(ledger.step_status("a"), "released")

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.step_status("a"), "reserved")


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("10.00"))
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log), 2)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_settle_or_release_twice(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = CostLedger("12.5")
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "12.50", "reserved": "2.50", "settled": "0.00", "available": "10.00"},
        )
        self.assertEqual(ledger.snapshot(), ledger.snapshot())

    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, str(e.amount), str(e.released)) for e in log],
            [
                ("reserve", "a", "3.00", "0.00"),
                ("reserve", "b", "2.00", "0.00"),
                ("settle", "a", "1.00", "2.00"),
                ("release", "b", "0.00", "2.00"),
            ],
        )
        self.assertEqual(log[-1].balance.to_dict()["available"], "9.00")


if __name__ == "__main__":
    unittest.main()
