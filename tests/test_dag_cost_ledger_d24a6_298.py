import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_298 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.124"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            step = f"s{index}"
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "ten")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))

    def test_release_frees_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("lint", "20")
        snap = ledger.release("lint")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("50.00"))
        self.assertEqual(ledger.step_state("lint"), StepState.RELEASED)

    def test_settle_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("c"))
        self.assertEqual(len(ledger.audit_log), 2)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "80")
        ledger.settle("a", "70")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "30.01")
        ledger.reserve("b", "30")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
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

    def test_closed_steps_cannot_be_settled_or_released_again(self) -> None:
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
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("10").reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("25")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "15")
            ledger.settle("fetch", "3.50")
            ledger.release("train")
            return [entry.to_dict() for entry in ledger.audit_log]

        entries = run()
        self.assertEqual(entries, run())
        self.assertEqual([e["sequence"] for e in entries], [1, 2, 3, 4])
        self.assertEqual(
            [(e["action"], e["step_id"]) for e in entries],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            entries[2],
            {
                "sequence": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "3.50",
                "released": "1.50",
                "snapshot": {
                    "cap": "25.00",
                    "reserved": "15.00",
                    "settled": "3.50",
                    "released": "1.50",
                    "available": "6.50",
                },
            },
        )
        self.assertEqual(entries[3]["snapshot"]["available"], "21.50")


if __name__ == "__main__":
    unittest.main()
