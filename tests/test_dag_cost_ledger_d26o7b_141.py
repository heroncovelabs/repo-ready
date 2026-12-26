import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_141 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.13"))
        self.assertEqual(snap.available, Decimal("9.88"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        remainder = ledger.settle("build", "27.35")
        self.assertEqual(remainder, Decimal("12.65"))
        self.assertEqual(ledger.released, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                available=Decimal("72.65"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("test", "20")
        self.assertEqual(ledger.settle("test", "20"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("deploy", "15.50")
        self.assertEqual(ledger.release("deploy"), Decimal("15.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("50.00"))

    def test_charge_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("60.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "100")
        ledger.settle("a", "70")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "30.01")
        ledger.reserve("b", "30")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_closed_step_cannot_be_settled_or_released_again(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "5")
        ledger.settle("a", "7.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", Decimal("10.00")),
                ("reserve", "b", Decimal("5.00")),
                ("settle", "a", Decimal("7.50")),
                ("release", "a", Decimal("2.50")),
                ("release", "b", Decimal("5.00")),
            ],
        )
        self.assertEqual(
            log[1].snapshot.as_dict(),
            {"cap": "20.00", "reserved": "15.00", "settled": "0.00", "available": "5.00"},
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "7.50", "available": "12.50"},
        )
        self.assertIsInstance(log[0], AuditEntry)

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("30")
            ledger.reserve("x", "12.345")
            ledger.settle("x", "9.999")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
