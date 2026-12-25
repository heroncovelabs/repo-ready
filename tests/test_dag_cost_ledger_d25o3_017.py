import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_017 import (
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.reserve("a", "0.105")
        self.assertEqual(snap.reserved, Decimal("0.11"))
        self.assertEqual(ledger.snapshot().cap, Decimal("10.00"))

    def test_repeated_dimes_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_amount_rejected(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("build", "2.00")
        snap = ledger.settle("build", "1.255")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("5.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("1.26"),
                released=Decimal("0.74"),
                available=Decimal("3.74"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_exact_settlement_has_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_overrun_within_available_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1.00")
        snap = ledger.settle("a", "1.50")
        self.assertEqual(snap.settled, Decimal("1.50"))
        self.assertEqual(snap.available, Decimal("3.50"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2.00")
        snap = ledger.release("a")
        self.assertEqual(snap.released, Decimal("2.00"))
        self.assertEqual(snap.available, Decimal("5.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.41")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.60"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settlement_overrun_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        ledger.reserve("b", "0.40")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "0.61")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_released_budget_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.25")
        ledger.reserve("b", "0.75")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "0.50")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_invalid_decimal_rejected(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_audit_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[tuple]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "4")
            ledger.settle("fetch", "2.50")
            ledger.release("build")
            return [
                (e.seq, e.action, e.step_id, e.amount, e.balance.as_dict())
                for e in ledger.audit_log
            ]

        entries = run()
        self.assertEqual(entries, run())
        self.assertEqual(
            [(seq, action, step, amount) for seq, action, step, amount, _ in entries],
            [
                (1, "reserve", "fetch", Decimal("3.00")),
                (2, "reserve", "build", Decimal("4.00")),
                (3, "settle", "fetch", Decimal("2.50")),
                (4, "release_remainder", "fetch", Decimal("0.50")),
                (5, "release", "build", Decimal("4.00")),
            ],
        )
        self.assertEqual(
            entries[-1][4],
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.50",
                "released": "4.50",
                "available": "7.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
