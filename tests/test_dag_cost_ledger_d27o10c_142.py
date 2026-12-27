import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_142 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))

    def test_exact_sum_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_bool_and_invalid(self) -> None:
        for bad in (0.1, True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)
        for bad in ("abc", "NaN", "Infinity", "-0.01", -1):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestReservationAndSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.755")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "1.50")
        snap = ledger.release("lint")
        self.assertEqual(snap.released, Decimal("1.50"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("lint"), "released")

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "3.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_refuses_settlement_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_terminal_steps_cannot_transition(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "0")


class TestAuditLog(unittest.TestCase):
    def test_ordered_deterministic_entries(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1.5")
        ledger.release("b")
        self.assertEqual(
            [entry.as_dict() for entry in ledger.audit_log],
            [
                {
                    "seq": 1,
                    "action": "reserve",
                    "step_id": "a",
                    "amount": "3.00",
                    "snapshot": {
                        "cap": "10.00",
                        "reserved": "3.00",
                        "settled": "0.00",
                        "released": "0.00",
                        "available": "7.00",
                    },
                },
                {
                    "seq": 2,
                    "action": "reserve",
                    "step_id": "b",
                    "amount": "2.00",
                    "snapshot": {
                        "cap": "10.00",
                        "reserved": "5.00",
                        "settled": "0.00",
                        "released": "0.00",
                        "available": "5.00",
                    },
                },
                {
                    "seq": 3,
                    "action": "settle",
                    "step_id": "a",
                    "amount": "1.50",
                    "snapshot": {
                        "cap": "10.00",
                        "reserved": "2.00",
                        "settled": "1.50",
                        "released": "1.50",
                        "available": "6.50",
                    },
                },
                {
                    "seq": 4,
                    "action": "release",
                    "step_id": "b",
                    "amount": "2.00",
                    "snapshot": {
                        "cap": "10.00",
                        "reserved": "0.00",
                        "settled": "1.50",
                        "released": "3.50",
                        "available": "8.50",
                    },
                },
            ],
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
