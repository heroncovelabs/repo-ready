import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_153 import (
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
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        ledger.settle("a", "0.10")
        ledger.settle("b", "0.20")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.30"))

    def test_rejects_float_and_bad_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                to_cents("x", bad)


class TestReservationsAndSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        remainder = ledger.settle("build", "25.555")
        self.assertEqual(remainder, Decimal("14.44"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.56"),
                released=Decimal("14.44"),
                available=Decimal("74.44"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.settle("a", "10"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.released, snap.available),
                         (Decimal("0.00"), Decimal("4.00"), Decimal("10.00")))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)


class TestBudgetRefusal(unittest.TestCase):
    def test_refuses_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.settle("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "21")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_frees_budget(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "10")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_rejects_duplicate_reservation(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_rejects_settling_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_rejects_double_settle_and_settle_after_release(self) -> None:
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

    def test_rejects_charge_above_hold(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "5.01")
        self.assertEqual(self.ledger.step_state("a"), StepState.RESERVED)

    def test_rejects_empty_step_id(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "20")
        ledger.reserve("build", "30")
        ledger.settle("fetch", "12.50")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("20.00")),
                ("reserve", "build", Decimal("30.00")),
                ("settle", "fetch", Decimal("12.50")),
                ("release_remainder", "fetch", Decimal("7.50")),
                ("release", "build", Decimal("30.00")),
            ],
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "100.00",
                "reserved": "0.00",
                "settled": "12.50",
                "released": "37.50",
                "available": "87.50",
            },
        )

    def test_log_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)


if __name__ == "__main__":
    unittest.main()
