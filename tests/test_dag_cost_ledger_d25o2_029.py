import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_029 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005"), Decimal("1.01"))
        self.assertEqual(ledger.reserve("b", Decimal("2.004")), Decimal("2.00"))
        self.assertEqual(ledger.settle("a", "0.335"), Decimal("0.67"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("2.00"),
                settled=Decimal("0.34"),
                available=Decimal("7.66"),
            ),
        )

    def test_repeated_tenths_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        released = ledger.settle("build", "27.35")
        self.assertEqual(released, Decimal("12.65"))
        self.assertEqual(ledger.released, Decimal("12.65"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("27.35"))
        self.assertEqual(snap.available, Decimal("72.65"))

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3.50")
        self.assertEqual(ledger.release("a"), Decimal("3.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_actual_above_hold_rejected_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.settle("a", "10"), Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")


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

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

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

    def test_settle_or_release_closed_step_rejected(self) -> None:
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


class TestAuditAndSnapshots(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.25")
        ledger.release("train")
        return ledger

    def test_audit_log_is_ordered(self) -> None:
        log = self._run().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.25"), Decimal("1.75")),
                ("release", "train", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(
            log[2].balance.as_dict(),
            {"cap": "20.00", "reserved": "10.00", "settled": "3.25", "available": "6.75"},
        )

    def test_snapshots_are_deterministic(self) -> None:
        first, second = self._run(), self._run()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.25", "available": "16.75"},
        )


if __name__ == "__main__":
    unittest.main()
