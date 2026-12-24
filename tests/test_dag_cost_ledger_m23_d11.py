import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_d11 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.10")
        ledger.reserve("c", "0.10")
        self.assertEqual(ledger.available, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.30"))

    def test_rejects_float_and_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        with self.assertRaises(TypeError):
            WorkflowCostLedger("10").reserve("a", True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("abc")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        entry = ledger.settle("build", "2.755")
        self.assertEqual(entry.amount, Decimal("2.76"))
        self.assertEqual(entry.released, Decimal("1.24"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_settle_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        entry = ledger.settle("a", "5")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("3.00"))
        self.assertEqual(ledger.available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_or_release_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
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
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("3.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("2.00"), Decimal("0.00")),
                ("settle", "a", Decimal("1.50"), Decimal("1.50")),
                ("release", "b", Decimal("0.00"), Decimal("2.00")),
            ],
        )
        self.assertEqual(
            log[1].snapshot.to_dict(),
            {"cap": "10.00", "reserved": "5.00", "settled": "0.00", "released": "0.00", "available": "5.00"},
        )
        self.assertEqual(
            list(log[-1].snapshot.to_dict().items()),
            [
                ("cap", "10.00"),
                ("reserved", "0.00"),
                ("settled", "1.50"),
                ("released", "3.50"),
                ("available", "8.50"),
            ],
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> list[object]:
            ledger = WorkflowCostLedger("7.77")
            ledger.reserve("x", "1.234")
            ledger.settle("x", "0.995")
            return list(ledger.audit_log)

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_view(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
