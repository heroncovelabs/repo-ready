import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_071 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("x", "1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("abc")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("Infinity")


class TestReserveAndSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.555")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                released=Decimal("1.44"),
                available=Decimal("7.44"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_records_no_release(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().available, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")

    def test_refuses_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")
        with self.assertRaises(LedgerError):
            self.ledger.step_state("ghost")

    def test_settle_or_release_twice(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "1")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "0")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "3.25")
            ledger.release("train")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in first.audit_log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "train", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.25")),
                (4, "release", "fetch", Decimal("1.75")),
                (5, "release", "train", Decimal("10.00")),
            ],
        )
        self.assertEqual(
            first.snapshot().as_dict(),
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
        self.assertEqual(ledger.audit_log[0].snapshot.reserved, Decimal("1.00"))


if __name__ == "__main__":
    unittest.main()
