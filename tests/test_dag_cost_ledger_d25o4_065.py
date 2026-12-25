import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_065 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_sums_are_exact(self) -> None:
        ledger = CostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_garbage(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents(0.1)  # type: ignore[arg-type]
        with self.assertRaises(LedgerError):
            to_cents("abc")
        with self.assertRaises(LedgerError):
            to_cents("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.555")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                released=Decimal("1.44"),
                available=Decimal("7.44"),
            ),
        )

    def test_full_charge_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s", "5")
        snap = ledger.settle("s", "5")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s", "3")
        snap = ledger.release("s")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.41")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.60"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.80")
        ledger.settle("a", "0.70")
        ledger.reserve("b", "0.30")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_charge_above_hold_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "2.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", Decimal("3.00")),
                ("reserve", "b", Decimal("2.00")),
                ("settle", "a", Decimal("2.50")),
                ("release", "b", Decimal("2.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[1].snapshot.reserved, Decimal("5.00"))
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.50",
                "released": "2.50",
                "available": "7.50",
            },
        )

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = CostLedger("7.77")
            ledger.reserve("x", "1.115")
            ledger.settle("x", "0.333")
            return [e.snapshot.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
