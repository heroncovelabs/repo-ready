import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_180 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_float_negative_and_non_finite(self) -> None:
        for bad in (0.1, True, None, "-0.01", Decimal("-5"), "NaN", "Infinity", "abc"):
            with self.subTest(value=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)  # type: ignore[arg-type]


class TestReservations(unittest.TestCase):
    def test_reserve_holds_budget(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        snap = ledger.reserve("build", "3.333")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("3.33"),
                settled=Decimal("0.00"),
                available=Decimal("6.67"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), "reserved")

    def test_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.10")
        snap = ledger.reserve("c", "0.10")
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertEqual(snap.reserved, Decimal("0.30"))

    def test_over_budget_reservation_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "1.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().available, Decimal("1.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.51")
        self.assertEqual(ledger.reserve("b", "0.50").available, Decimal("0.00"))

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_rejects_negative_amounts_and_bad_step_ids(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.755")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.76"))
        self.assertEqual(snap.available, Decimal("7.24"))
        self.assertEqual(ledger.released, Decimal("1.24"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.24"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.50")
        ledger.settle("a", "2.50")
        self.assertEqual(ledger.released, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.released, Decimal("3.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_settlement_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestInvalidTransitions(unittest.TestCase):
    def test_settle_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.settle("ghost", "1")

    def test_release_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.release("ghost")

    def test_cannot_settle_twice_or_after_release(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already released"):
            ledger.settle("b", "0")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "4.25")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("4.25"), Decimal("0.75")),
                ("release", "train", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "4.25", "available": "15.75"},
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = self.run_workflow()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
