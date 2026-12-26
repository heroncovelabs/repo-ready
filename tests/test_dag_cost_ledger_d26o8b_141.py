import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_141 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", "0.124")
        self.assertEqual(ledger.step("a").hold, Decimal("0.13"))
        self.assertEqual(ledger.step("b").hold, Decimal("0.12"))
        self.assertEqual(ledger.reserved, Decimal("0.25"))
        self.assertEqual(ledger.available, Decimal("9.75"))

    def test_repeated_tenths_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for name in ("a", "b", "c"):
            ledger.reserve(name, "0.10")
            ledger.settle(name, "0.10")
        self.assertEqual(ledger.settled, Decimal("0.30"))
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)  # type: ignore[arg-type]
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        snapshot = ledger.settle("build", "27.35")
        record = ledger.step("build")
        self.assertEqual(record.state, "settled")
        self.assertEqual(record.charged, Decimal("27.35"))
        self.assertEqual(record.released, Decimal("12.65"))
        self.assertEqual(ledger.released, Decimal("12.65"))
        self.assertEqual(
            snapshot,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                available=Decimal("72.65"),
            ),
        )

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("skip", "4")
        ledger.release("skip")
        self.assertEqual(ledger.released, Decimal("4.00"))
        self.assertEqual(ledger.available, Decimal("10.00"))
        self.assertEqual(ledger.settled, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step("a").state, "reserved")


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.available, Decimal("20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        ledger.reserve("b", "20.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.available, Decimal("0.00"))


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

    def test_invalid_decimal_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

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

    def test_settling_twice_or_after_release_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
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
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "7.50")
        ledger.settle("a", "3.25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("7.50"), Decimal("0.00")),
                ("settle", "a", Decimal("3.25"), Decimal("1.75")),
                ("release", "b", Decimal("0.00"), Decimal("7.50")),
            ],
        )
        self.assertEqual(
            [e.snapshot.as_dict() for e in log],
            [
                {"cap": "20.00", "reserved": "5.00", "settled": "0.00", "available": "15.00"},
                {"cap": "20.00", "reserved": "12.50", "settled": "0.00", "available": "7.50"},
                {"cap": "20.00", "reserved": "7.50", "settled": "3.25", "available": "9.25"},
                {"cap": "20.00", "reserved": "0.00", "settled": "3.25", "available": "16.75"},
            ],
        )

    def test_identical_operations_yield_identical_logs(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.005")
            return ledger

        self.assertEqual(run().audit_log, run().audit_log)

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
