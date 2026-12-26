import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_080 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.334"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.46"))
        self.assertEqual(snap.available, Decimal("9.55"))

    def test_repeated_tenths_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step_id in ("a", "b", "c"):
            ledger.reserve(step_id, "0.10")
            ledger.settle(step_id, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_amounts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "27.35")
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.amount, Decimal("27.35"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("27.35"))
        self.assertEqual(snap.released, Decimal("12.65"))
        self.assertEqual(snap.available, Decimal("72.65"))
        hold = ledger.step("build")
        self.assertEqual(hold.status, "settled")
        self.assertEqual(hold.released, Decimal("12.65"))

    def test_exact_settlement_logs_no_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        entry = ledger.release("a")
        self.assertEqual(entry.amount, Decimal("4.50"))
        self.assertEqual(ledger.step("a").status, "released")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settlement_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step("a").status, "reserved")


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

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_step_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        with self.assertRaises(LedgerError):
            ledger.release("b")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_snapshot_as_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("a", "10")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "25.00",
                "reserved": "10.00",
                "settled": "0.00",
                "released": "0.00",
                "available": "15.00",
            },
        )
        self.assertEqual(ledger.snapshot(), ledger.snapshot())

    def test_audit_log_is_ordered_with_balances(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.25")
        ledger.release("b")
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in ledger.audit_log],
            [
                (1, "reserve", "a", Decimal("8.00")),
                (2, "reserve", "b", Decimal("5.00")),
                (3, "settle", "a", Decimal("6.25")),
                (4, "release", "a", Decimal("1.75")),
                (5, "release", "b", Decimal("5.00")),
            ],
        )
        self.assertEqual(
            ledger.audit_log[2],
            AuditEntry(
                sequence=3,
                action="settle",
                step_id="a",
                amount=Decimal("6.25"),
                balance=BalanceSnapshot(
                    cap=Decimal("20.00"),
                    reserved=Decimal("5.00"),
                    settled=Decimal("6.25"),
                    released=Decimal("1.75"),
                    available=Decimal("8.75"),
                ),
            ),
        )
        final = ledger.audit_log[-1].balance
        self.assertEqual(final, ledger.snapshot())
        self.assertEqual(final.available, Decimal("13.75"))

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
