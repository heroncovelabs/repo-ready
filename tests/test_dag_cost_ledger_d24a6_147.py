import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_147 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.3349"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.01"),
                reserved=Decimal("0.46"),
                settled=Decimal("0.00"),
                available=Decimal("9.55"),
            ),
        )

    def test_repeated_tenths_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_floats_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger(5)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("build", "2.00")
        snap = ledger.settle("build", "1.37")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("1.37"))
        self.assertEqual(snap.available, Decimal("3.63"))
        self.assertEqual(ledger.released, Decimal("0.63"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.63"))

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("build", "2")
        ledger.settle("build", "2")
        self.assertEqual(ledger.released, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "1.25")
        snap = ledger.release("lint")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.released, Decimal("1.25"))

    def test_actual_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("build", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_exactly_reaching_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.50")
        ledger.reserve("b", "1.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserving_closed_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "0")


class TestAuditAndSnapshots(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "2.50")
        ledger.reserve("build", "4")
        ledger.settle("fetch", "2.10")
        ledger.release("build")
        return ledger

    def test_audit_log_is_ordered_with_snapshots(self) -> None:
        log = self._run().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[2],
            AuditEntry(
                sequence=3,
                action="settle",
                step_id="fetch",
                amount=Decimal("2.10"),
                released=Decimal("0.40"),
                balance=BalanceSnapshot(
                    cap=Decimal("10.00"),
                    reserved=Decimal("4.00"),
                    settled=Decimal("2.10"),
                    available=Decimal("3.90"),
                ),
            ),
        )

    def test_snapshots_are_deterministic(self) -> None:
        first = [e.balance.as_dict() for e in self._run().audit_log]
        second = [e.balance.as_dict() for e in self._run().audit_log]
        self.assertEqual(first, second)
        self.assertEqual(
            first[-1],
            {"cap": "10.00", "reserved": "0.00", "settled": "2.10", "available": "7.90"},
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = self._run()
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        ledger.reserve("deploy", "1")
        self.assertEqual(len(log), 4)
        self.assertEqual(len(ledger.audit_log), 5)


if __name__ == "__main__":
    unittest.main()
