import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_335 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.1249"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_no_float_drift_across_many_steps(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_floats_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_non_finite_and_garbage_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("NaN", "Infinity", "abc"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "30.00")
        snap = ledger.settle("build", "12.34")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("12.34"),
                available=Decimal("87.66"),
            ),
        )
        self.assertEqual(ledger.released, Decimal("17.66"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("17.66"))

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("4.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.released, Decimal("6.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "40")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("40.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "40")
        ledger.reserve("b", "10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))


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

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_step_cannot_be_settled_or_released(self) -> None:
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

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "8")
            ledger.settle("fetch", "4.50")
            ledger.release("build")
            return [entry.to_dict() for entry in ledger.audit_log]

        entries = run()
        self.assertEqual(entries, run())
        self.assertEqual([e["seq"] for e in entries], [1, 2, 3, 4])
        self.assertEqual(
            [(e["action"], e["step_id"]) for e in entries],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            entries[2],
            {
                "seq": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "4.50",
                "released": "0.50",
                "balance": {
                    "cap": "20.00",
                    "reserved": "8.00",
                    "settled": "4.50",
                    "available": "7.50",
                },
            },
        )
        self.assertEqual(entries[3]["balance"]["available"], "15.50")

    def test_snapshot_identity_holds(self) -> None:
        ledger = WorkflowCostLedger("9.99")
        ledger.reserve("a", "3.33")
        ledger.settle("a", "1.11")
        ledger.reserve("b", "2.22")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap - snap.reserved - snap.settled, snap.available)
        self.assertEqual(snap.to_dict()["available"], "6.66")


if __name__ == "__main__":
    unittest.main()
