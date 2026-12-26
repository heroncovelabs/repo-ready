import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_180 import (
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

    def test_repeated_thirds_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, Decimal("1") / Decimal("3"))
        for step in ("a", "b", "c"):
            ledger.settle(step, "0.333")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.99"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_rejects_float_and_bool(self) -> None:
        ledger = WorkflowCostLedger(100)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)

    def test_rejects_invalid_and_non_finite(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("build", "20.00")
        snap = ledger.settle("build", "12.34")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("50.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("12.34"),
                released=Decimal("7.66"),
                available=Decimal("37.66"),
            ),
        )

    def test_zero_charge_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2")
        snap = ledger.settle("lint", "0")
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("2.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("deploy", "3")
        snap = ledger.release("deploy")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_settling_more_than_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("test", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("test", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        snap = ledger.reserve("b", "4.00")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.reserve("b", "3").available, Decimal("0.00"))

    def test_refused_reservation_leaves_no_trace(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log, ())
        ledger.reserve("a", "1")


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

    def test_closed_steps_cannot_transition_again(self) -> None:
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
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("a", "5")
            ledger.reserve("b", "5")
            ledger.settle("a", "3.50")
            ledger.release("b")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", Decimal("5.00")),
                ("reserve", "b", Decimal("5.00")),
                ("settle", "a", Decimal("3.50")),
                ("release", "a", Decimal("1.50")),
                ("release", "b", Decimal("5.00")),
            ],
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "6.50",
                "available": "16.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
