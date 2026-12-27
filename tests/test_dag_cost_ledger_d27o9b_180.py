import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_180 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        snap = ledger.reserve("fetch", "0.125")
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.13"))
        self.assertEqual(snap.available, Decimal("9.88"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", True)

    def test_non_finite_and_malformed_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("NaN", "Infinity", "ten"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                available=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.released, Decimal("12.65"))

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("build", "20")
        ledger.settle("build", "20")
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("lint", "5.50")
        snap = ledger.release("lint")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("50.00"))
        self.assertEqual(ledger.released, Decimal("5.50"))

    def test_settlement_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("build", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestBudget(unittest.TestCase):
    def test_reservation_over_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("25.00")
        ledger.reserve("a", "20.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5.01")
        snap = ledger.reserve("b", "5.00")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_released_remainder_is_available_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        snap = ledger.reserve("b", "6")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_refused_reservation_leaves_no_trace(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.01")
        self.assertEqual(ledger.audit_log(), ())
        ledger.reserve("a", "1")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settling_or_releasing_twice_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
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


class TestAuditLog(unittest.TestCase):
    def test_audit_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "30")
        ledger.reserve("build", "50")
        ledger.settle("fetch", "12.40")
        ledger.release("build")
        log = ledger.audit_log()
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("30.00")),
                (2, "reserve", "build", Decimal("50.00")),
                (3, "settle", "fetch", Decimal("12.40")),
                (4, "release", "fetch", Decimal("17.60")),
                (5, "release", "build", Decimal("50.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(
            log[2].snapshot.as_dict(),
            {"cap": "100.00", "reserved": "50.00", "settled": "12.40", "available": "37.60"},
        )
        self.assertEqual(log[-1].snapshot, ledger.snapshot())

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.111")
            return [e.snapshot.as_dict() for e in ledger.audit_log()]

        self.assertEqual(run(), run())
        self.assertEqual(list(run()[0]), ["cap", "reserved", "settled", "available"])


if __name__ == "__main__":
    unittest.main()
