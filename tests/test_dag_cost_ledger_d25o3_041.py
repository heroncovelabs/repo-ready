import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_041 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(Decimal("2.6749")), Decimal("2.67"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_float_bool_and_garbage(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(value=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


class TestWorkflowCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(Decimal("10.00"), Decimal("0.00"), Decimal("0.00"), Decimal("10.00")),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_exact_cent_rounding_has_no_float_drift(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.1")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.reserved, Decimal("1.00"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_reservation_amount_rounded_half_up(self) -> None:
        ledger = WorkflowCostLedger("5")
        snapshot = ledger.reserve("a", "1.005")
        self.assertEqual(snapshot.reserved, Decimal("1.01"))
        self.assertEqual(snapshot.available, Decimal("3.99"))

    def test_settlement_releases_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        snapshot = ledger.settle("a", "2.755")
        self.assertEqual(
            snapshot.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.76", "available": "7.24"},
        )
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.amount, Decimal("2.76"))
        self.assertEqual(entry.released, Decimal("1.24"))

    def test_settle_full_reservation_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "3")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("3.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        snapshot = ledger.release("a")
        self.assertEqual(snapshot.available, Decimal("10.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("6.00"))

    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3.00")

    def test_settle_above_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))

    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_invalid_transitions_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")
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
        with self.assertRaises(LedgerError):
            ledger.release("b")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list[tuple[object, ...]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "7.50")
            ledger.settle("fetch", "3.25")
            ledger.release("build")
            return [
                (e.sequence, e.action, e.step_id, str(e.amount), str(e.released), e.snapshot.as_dict())
                for e in ledger.audit_log
            ]

        expected = [
            (1, "reserve", "fetch", "5.00", "0.00",
             {"cap": "20.00", "reserved": "5.00", "settled": "0.00", "available": "15.00"}),
            (2, "reserve", "build", "7.50", "0.00",
             {"cap": "20.00", "reserved": "12.50", "settled": "0.00", "available": "7.50"}),
            (3, "settle", "fetch", "3.25", "1.75",
             {"cap": "20.00", "reserved": "7.50", "settled": "3.25", "available": "9.25"}),
            (4, "release", "build", "0.00", "7.50",
             {"cap": "20.00", "reserved": "0.00", "settled": "3.25", "available": "16.75"}),
        ]
        self.assertEqual(run(), expected)
        self.assertEqual(run(), run())

    def test_snapshot_values_are_decimal(self) -> None:
        ledger = WorkflowCostLedger(Decimal("1"))
        ledger.reserve("a", 1)
        snapshot = ledger.snapshot()
        for value in (snapshot.cap, snapshot.reserved, snapshot.settled, snapshot.available):
            self.assertIsInstance(value, Decimal)


if __name__ == "__main__":
    unittest.main()
