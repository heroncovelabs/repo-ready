import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_017 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        snap = ledger.reserve("fetch", Decimal("3.335"))
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("3.34"))
        self.assertEqual(snap.available, Decimal("6.67"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.45")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.45"),
                released=Decimal("12.55"),
                available=Decimal("72.55"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.55"))

    def test_release_frees_full_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("deploy", "20")
        snap = ledger.release("deploy")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("50.00"))

    def test_charge_above_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("test", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("test", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("a", "20")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "5.01")
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("a", "20")
        snap = ledger.reserve("b", "5")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_released_budget_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        snap = ledger.reserve("b", "6")
        self.assertEqual(snap.available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_non_numeric_amount_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "ten")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "NaN")

    def test_duplicate_reservation_is_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")

    def test_reservation_after_settlement_is_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settlement_is_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("100")
            ledger.reserve("a", "30")
            ledger.reserve("b", "20")
            ledger.settle("a", "25.50")
            ledger.release("b")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("30.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("20.00"), Decimal("0.00")),
                ("settle", "a", Decimal("25.50"), Decimal("4.50")),
                ("release", "b", Decimal("0.00"), Decimal("20.00")),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.to_dict(),
            {
                "cap": "100.00",
                "reserved": "0.00",
                "settled": "25.50",
                "released": "24.50",
                "available": "74.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
