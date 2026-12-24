import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_259 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepStatus,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("wf", "10.005")
        self.assertEqual(ledger.cap, Decimal("10.01"))
        self.assertEqual(ledger.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(ledger.reserve("b", Decimal("0.124")), Decimal("0.12"))
        self.assertEqual(ledger.snapshot().available, Decimal("9.76"))

    def test_repeated_small_amounts_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("wf", 1)
        for i in range(10):
            ledger.reserve(f"s{i}", "0.1")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger("wf", 1.5)
        ledger = WorkflowCostLedger("wf", 10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("wf", "100")
        ledger.reserve("build", "40.00")
        released = ledger.settle("build", "27.35")
        self.assertEqual(released, Decimal("12.65"))
        self.assertEqual(ledger.step_status("build"), StepStatus.SETTLED)
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("wf", "5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("wf", "10")
        ledger.reserve("a", "3.50")
        self.assertEqual(ledger.release("a"), Decimal("3.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.50"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_status("a"), StepStatus.RELEASED)

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("wf", "10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "10")
        ledger.reserve("a", "7.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.51")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_refusal_leaves_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("wf", "1")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.audit_log, ())
        with self.assertRaises(LedgerError):
            ledger.step_status("a")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("wf", "100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_status("a"), StepStatus.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("wf", "50")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("wf", "-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")

    def test_empty_identifiers_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("wf", "20")
        ledger.reserve("fetch", "8")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "6.25")
        ledger.release("train")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            log[2],
            AuditEntry(
                sequence=3,
                action="settle",
                step_id="fetch",
                amount=Decimal("6.25"),
                released=Decimal("1.75"),
                balance=BalanceSnapshot(
                    cap=Decimal("20.00"),
                    reserved=Decimal("10.00"),
                    settled=Decimal("6.25"),
                    released=Decimal("1.75"),
                    available=Decimal("3.75"),
                ),
            ),
        )
        self.assertEqual(
            log[-1].balance.to_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "6.25",
                "released": "11.75",
                "available": "13.75",
            },
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("wf", "9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.005")
            return ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
