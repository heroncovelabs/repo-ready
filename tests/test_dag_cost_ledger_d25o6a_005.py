import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_005 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.105"), Decimal("0.11"))
        self.assertEqual(to_cents("x", "0.104"), Decimal("0.10"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_exact_sum_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_float_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("abc")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snapshot = ledger.settle("build", "2.755")
        self.assertEqual(
            snapshot,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "5")
        snapshot = ledger.settle("s", "5")
        self.assertEqual(snapshot.released, Decimal("0.00"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "3.50")
        snapshot = ledger.release("s")
        self.assertEqual(snapshot.released, Decimal("3.50"))
        self.assertEqual(snapshot.available, Decimal("5.00"))
        self.assertIs(ledger.step_state("s"), StepState.RELEASED)

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("s", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("s", "1.01")
        self.assertIs(ledger.step_state("s"), StepState.RESERVED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "7.00")
        ledger.reserve("b", "3.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_rounded_amount_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_reservation_after_settlement_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "2")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "10")
            ledger.settle("fetch", "3.25")
            ledger.release("build")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.25"), Decimal("1.75")),
                ("release", "build", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.25",
                "released": "11.75",
                "available": "16.75",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
