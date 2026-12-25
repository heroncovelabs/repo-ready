import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_180 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_cap_and_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.3349"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.46"))
        self.assertEqual(snap.available, Decimal("9.55"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_amounts(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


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
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        snap = ledger.settle("a", "20")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("30.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("50.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "40.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("60.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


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

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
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
            ledger.reserve("  ", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "15")
        ledger.settle("fetch", "3.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(log[1].balance.available, Decimal("5.00"))
        self.assertEqual(
            log[-1].to_dict(),
            {
                "sequence": 4,
                "action": "release",
                "step_id": "train",
                "amount": "0.00",
                "released": "15.00",
                "balance": {
                    "cap": "25.00",
                    "reserved": "0.00",
                    "settled": "3.50",
                    "released": "16.50",
                    "available": "21.50",
                },
            },
        )

    def test_identical_workflows_are_deterministic(self) -> None:
        first = [e.to_dict() for e in self.run_workflow().audit_log]
        second = [e.to_dict() for e in self.run_workflow().audit_log]
        self.assertEqual(first, second)

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 4)


if __name__ == "__main__":
    unittest.main()
