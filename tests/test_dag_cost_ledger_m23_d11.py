import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_d11 import (
    BalanceSnapshot,
    CostLedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", Decimal("1.235")), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settlement_amount_is_rounded(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.333")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.33"))
        self.assertEqual(ledger.released_usd, Decimal("0.67"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "25.50")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.50"),
                available=Decimal("74.50"),
            ),
        )
        self.assertEqual(ledger.released_usd, Decimal("14.50"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("14.50"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "3.00")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.released_usd, Decimal("3.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_settle_at_zero_releases_everything(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("2.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-1")

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "Infinity")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(CostLedgerError):
            ledger.settle("b", "1")

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("", "1")


class TestSnapshotsAndAudit(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("build", "20.005")
        ledger.settle("fetch", "7.25")
        ledger.release("build")
        return ledger

    def test_audit_log_is_ordered_and_complete(self) -> None:
        log = self._run().audit_log
        self.assertEqual([entry.sequence for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id) for entry in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[-1].as_dict(),
            {
                "sequence": 4,
                "action": "release",
                "step_id": "build",
                "amount": "0.00",
                "released": "20.01",
                "balance": {
                    "cap": "50.00",
                    "reserved": "0.00",
                    "settled": "7.25",
                    "available": "42.75",
                },
            },
        )

    def test_snapshots_are_deterministic(self) -> None:
        first = [entry.as_dict() for entry in self._run().audit_log]
        second = [entry.as_dict() for entry in self._run().audit_log]
        self.assertEqual(first, second)
        self.assertEqual(
            list(self._run().snapshot().as_dict()), ["cap", "reserved", "settled", "available"]
        )

    def test_audit_log_is_read_only_view(self) -> None:
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
