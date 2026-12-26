import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_092 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_negative_and_non_finite(self) -> None:
        for bad in ("-0.01", "NaN", "Infinity", "abc"):
            with self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(0.1)
        with self.assertRaises(TypeError):
            to_cents(True)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_cent_rounding_sums_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(3):
            ledger.reserve(f"s{i}", "0.333")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))
        self.assertIsInstance(snap.available, Decimal)

    def test_settlement_releases_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.455")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.46"),
                available=Decimal("72.54"),
            ),
        )
        self.assertEqual(ledger.released_total, Decimal("12.54"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("lint", "4")
        snap = ledger.release("lint")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.released_total, Decimal("4.00"))
        self.assertEqual(ledger.step_state("lint"), StepState.RELEASED)

    def test_refuses_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.settle("a", "20")
        ledger.reserve("b", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log), 3)

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.5")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(len(ledger.audit_log), 2)

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("test", "8")
            ledger.settle("fetch", "3.50")
            ledger.release("test")
            return [entry.to_dict() for entry in ledger.audit_log]

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e["sequence"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [e["action"] for e in log], ["reserve", "reserve", "settle", "release"]
        )
        self.assertEqual(
            log[2],
            {
                "sequence": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "3.50",
                "released": "1.50",
                "balance": {
                    "cap": "20.00",
                    "reserved": "8.00",
                    "settled": "3.50",
                    "available": "8.50",
                },
            },
        )
        self.assertEqual(log[3]["balance"]["available"], "16.50")


if __name__ == "__main__":
    unittest.main()
