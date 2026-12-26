import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_080 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


def _snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        ledger.reserve("a", "0.125")
        ledger.settle("a", "0.004")
        self.assertEqual(ledger.snapshot(), _snap("10.01", "0.00", "0.00", "0.13", "10.01"))

    def test_repeated_tenths_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger(Decimal("0.30"))
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
            ledger.settle(step, "0.1")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.settled, Decimal("0.30"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        self.assertEqual(ledger.snapshot(), _snap("100.00", "40.00", "0.00", "0.00", "60.00"))
        snapshot = ledger.settle("build", "27.35")
        self.assertEqual(snapshot, _snap("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_exact_settlement_has_no_remainder_entry(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        snapshot = ledger.release("a")
        self.assertEqual(snapshot, _snap("50.00", "0.00", "0.00", "20.00", "50.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), _snap("10.00", "6.00", "0.00", "0.00", "4.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_and_malformed_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        for bad in ("-0.01", "abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("b", bad)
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

    def test_closed_steps_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        for step in ("a", "b"):
            with self.assertRaises(LedgerError):
                ledger.settle(step, "1")
            with self.assertRaises(LedgerError):
                ledger.release(step)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "3.50")
            ledger.release("train")
            return ledger

        ledger = run()
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00")),
                ("reserve", "train", Decimal("10.00")),
                ("settle", "fetch", Decimal("3.50")),
                ("release_remainder", "fetch", Decimal("1.50")),
                ("release", "train", Decimal("10.00")),
            ],
        )
        self.assertEqual(log[2].snapshot, _snap("20.00", "11.50", "3.50", "0.00", "5.00"))
        self.assertEqual(log[3].snapshot, _snap("20.00", "10.00", "3.50", "1.50", "6.50"))
        self.assertEqual(log[-1].snapshot, _snap("20.00", "0.00", "3.50", "11.50", "16.50"))
        self.assertEqual(log, run().audit_log)
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "16.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
