import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_029 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.334"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.46"))
        self.assertEqual(snap.available, Decimal("9.55"))

    def test_repeated_cents_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_amounts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)  # type: ignore[arg-type]
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)  # type: ignore[arg-type]

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log, ())


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.355")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.36"),
                released=Decimal("12.64"),
                available=Decimal("72.64"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.64"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        snap = ledger.settle("a", "10")
        self.assertEqual(snap.settled, Decimal("10.00"))
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), "released")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertIsNone(ledger.step_state("b"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.settle("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "21")

    def test_rounding_up_can_push_past_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")
        self.assertEqual(self.ledger.step_state("a"), "reserved")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.assertEqual(self.ledger.snapshot().settled, Decimal("5.00"))

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settle_twice_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")

    def test_settle_above_hold_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "5.01")
        self.assertEqual(self.ledger.step_state("a"), "reserved")


class TestAuditAndSnapshots(unittest.TestCase):
    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "10")
            ledger.settle("fetch", "2.50")
            ledger.release("build")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("2.50"), Decimal("2.50")),
                ("release", "build", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(log[1].balance.available, Decimal("5.00"))
        self.assertEqual(log[-1].balance.available, Decimal("17.50"))

    def test_snapshot_as_dict(self) -> None:
        ledger = WorkflowCostLedger("12.5")
        ledger.reserve("a", "2")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "12.50",
                "reserved": "2.00",
                "settled": "0.00",
                "released": "0.00",
                "available": "10.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
