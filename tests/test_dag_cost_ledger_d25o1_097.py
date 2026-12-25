import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_097 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "1.005")
        ledger.reserve("b", Decimal("2.004"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("3.01"))
        self.assertEqual(snap.available, Decimal("7.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for index in range(3):
            ledger.reserve(f"s{index}", "0.10")
            ledger.settle(f"s{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)  # type: ignore[arg-type]
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("build", "40.00")
        ledger.settle("build", "27.35")
        step = ledger.step("build")
        self.assertEqual(step.status, "settled")
        self.assertEqual(step.charged, Decimal("27.35"))
        self.assertEqual(step.released, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "15")
        ledger.release("a")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("15.00"))
        self.assertEqual(snap.available, Decimal("20.00"))
        self.assertEqual(ledger.step("a").status, "released")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step("a").status, "reserved")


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

    def test_non_finite_and_malformed_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("NaN", "Infinity", "ten"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_step_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        ledger.settle("a", "25.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([entry.seq for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id, entry.amount) for entry in log],
            [
                ("reserve", "a", Decimal("30.00")),
                ("reserve", "b", Decimal("20.00")),
                ("settle", "a", Decimal("25.50")),
                ("release", "b", Decimal("20.00")),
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

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("12.34")
            ledger.reserve("x", "5.555")
            ledger.settle("x", "4.444")
            return ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
