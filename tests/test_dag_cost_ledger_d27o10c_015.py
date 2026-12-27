import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_015 import (
    ACTION_RELEASE,
    ACTION_RESERVE,
    ACTION_SETTLE,
    STATE_RELEASED,
    STATE_RESERVED,
    STATE_SETTLED,
    BalanceSnapshot,
    CostLedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(str(to_cents("-0")), "0.00")

    def test_repeated_small_charges_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.settled, Decimal("0.30"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_floats_and_invalid_values_are_refused(self) -> None:
        for value in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(value=value):
                with self.assertRaises(CostLedgerError):
                    to_cents(value)  # type: ignore[arg-type]

    def test_negative_amounts_are_refused(self) -> None:
        for value in ("-0.01", "-0.001", -5):
            with self.subTest(value=value):
                with self.assertRaises(CostLedgerError):
                    to_cents(value)
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("b", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("b", "-0.50")


class TestReservationsAndSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("extract", "40.00")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("40.00"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("60.00"),
            ),
        )
        after = ledger.settle("extract", "27.355")
        self.assertEqual(after.reserved, Decimal("0.00"))
        self.assertEqual(after.settled, Decimal("27.36"))
        self.assertEqual(after.released, Decimal("12.64"))
        self.assertEqual(after.available, Decimal("72.64"))
        self.assertEqual(ledger.step_state("extract"), STATE_SETTLED)
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.64"))

    def test_settling_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        after = ledger.settle("a", "5")
        self.assertEqual(after.settled, Decimal("5.00"))
        self.assertEqual(after.released, Decimal("0.00"))
        self.assertEqual(after.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        after = ledger.release("a")
        self.assertEqual(after.reserved, Decimal("0.00"))
        self.assertEqual(after.released, Decimal("4.50"))
        self.assertEqual(after.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), STATE_RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertEqual(ledger.step_state("b"), STATE_RESERVED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        ledger.settle("a", "0.99")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "0.02")
        ledger.reserve("b", "0.01")

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), STATE_RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("ghost")
        self.assertEqual(ledger.audit_log, ())

    def test_closed_steps_cannot_be_settled_or_released(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        for step in ("a", "b"):
            with self.subTest(step=step):
                with self.assertRaises(CostLedgerError):
                    ledger.settle(step, "1")
                with self.assertRaises(CostLedgerError):
                    ledger.release(step)

    def test_blank_step_id_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for step_id in ("", "  ", None):
            with self.subTest(step_id=step_id):
                with self.assertRaises(CostLedgerError):
                    ledger.reserve(step_id, "1")  # type: ignore[arg-type]


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "20")
        ledger.reserve("train", "25")
        ledger.settle("fetch", "12.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_balances(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([entry.sequence for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id) for entry in log],
            [
                (ACTION_RESERVE, "fetch"),
                (ACTION_RESERVE, "train"),
                (ACTION_SETTLE, "fetch"),
                (ACTION_RELEASE, "train"),
            ],
        )
        self.assertEqual(
            log[-1].to_dict(),
            {
                "sequence": 4,
                "action": "release",
                "step_id": "train",
                "amount": "0.00",
                "released": "25.00",
                "balance": {
                    "cap": "50.00",
                    "reserved": "0.00",
                    "settled": "12.50",
                    "released": "32.50",
                    "available": "37.50",
                },
            },
        )

    def test_snapshots_are_deterministic(self) -> None:
        first = self.run_workflow()
        second = self.run_workflow()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(
            [entry.to_dict() for entry in first.audit_log],
            [entry.to_dict() for entry in second.audit_log],
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        ledger.reserve("report", "1")
        self.assertEqual(len(log), 4)
        self.assertEqual(len(ledger.audit_log), 5)


if __name__ == "__main__":
    unittest.main()
