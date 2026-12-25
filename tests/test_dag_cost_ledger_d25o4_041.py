import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_041 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.reserve("a", "0.105"), Decimal("0.11"))
        self.assertEqual(ledger.reserve("b", "0.104"), Decimal("0.10"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.01"),
                reserved=Decimal("0.21"),
                settled=Decimal("0.00"),
                available=Decimal("9.80"),
            ),
        )

    def test_repeated_thirds_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, Decimal(1) / Decimal(3))
            ledger.settle(step, Decimal(1) / Decimal(3))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.settled, Decimal("0.99"))
        self.assertEqual(snapshot.available, Decimal("0.01"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("plan", "2.50")
        released = ledger.settle("plan", "1.75")
        self.assertEqual(released, Decimal("0.75"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "5.00", "reserved": "0.00", "settled": "1.75", "available": "3.25"},
        )

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("plan", "2")
        self.assertEqual(ledger.settle("plan", "2"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("2.00"))

    def test_release_frees_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("plan", "4")
        self.assertEqual(ledger.release("plan"), Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_settle_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("plan", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("plan", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "2.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.51")
        ledger.reserve("b", "0.50")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_non_finite_and_malformed_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("NaN", "Infinity", "abc"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_or_release_twice_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "4")
        ledger.reserve("build", "3")
        ledger.settle("fetch", "2.50")
        ledger.release("build")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("4.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("3.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("2.50"), Decimal("1.50")),
                ("release", "build", Decimal("0.00"), Decimal("3.00")),
            ],
        )
        self.assertEqual(
            [e.balance.as_dict() for e in log],
            [
                {"cap": "10.00", "reserved": "4.00", "settled": "0.00", "available": "6.00"},
                {"cap": "10.00", "reserved": "7.00", "settled": "0.00", "available": "3.00"},
                {"cap": "10.00", "reserved": "3.00", "settled": "2.50", "available": "4.50"},
                {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
            ],
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(ledger.audit_log, ledger.audit_log)


if __name__ == "__main__":
    unittest.main()
