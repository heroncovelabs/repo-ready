import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_141 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.1249"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_repeated_small_amounts_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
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

    def test_zero_actual_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2.50")
        snap = ledger.settle("lint", 0)
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("2.50"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("build", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("deploy", "7.50")
        snap = ledger.release("deploy")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("20.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_exactly_filling_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        snap = ledger.reserve("b", "20")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "40")
        ledger.settle("a", "35")
        ledger.reserve("b", "15")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.004")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settling_or_releasing_twice_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "2.5")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", Decimal("4.00")),
                ("reserve", "b", Decimal("3.00")),
                ("settle", "a", Decimal("2.50")),
                ("release", "b", Decimal("3.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[1].balance.available, Decimal("3.00"))
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(
            list(ledger.snapshot().as_dict().items()),
            [
                ("cap", "10.00"),
                ("reserved", "4.00"),
                ("settled", "0.00"),
                ("released", "0.00"),
                ("available", "6.00"),
            ],
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
