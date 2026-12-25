import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_005 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_amounts(self) -> None:
        for bad in (0.1, True, "abc", "NaN", "Infinity", None):
            with self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")


class TestReservationAndSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("4.00"),
                settled=Decimal("0.00"),
                available=Decimal("6.00"),
            ),
        )
        snap = ledger.settle("fetch", "2.755")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.76"))
        self.assertEqual(snap.available, Decimal("7.24"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.amount, Decimal("2.76"))
        self.assertEqual(entry.released, Decimal("1.24"))
        self.assertEqual(ledger.step_state("fetch"), StepState.SETTLED)

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("3.00"))

    def test_over_budget_refusal(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        before = ledger.snapshot()
        self.assertEqual(before.available, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log), 2)
        ledger.settle("a", "5.00")
        ledger.reserve("c", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("d", "0.01")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_or_release_twice(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_ordered_deterministic_entries(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("extract", "5")
            ledger.reserve("transform", "7.5")
            ledger.settle("extract", "4.99")
            ledger.release("transform")
            return [entry.to_dict() for entry in ledger.audit_log]

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e["action"], e["step_id"]) for e in log],
            [
                ("reserve", "extract"),
                ("reserve", "transform"),
                ("settle", "extract"),
                ("release", "transform"),
            ],
        )
        self.assertEqual(
            log[-1]["balance"],
            {"cap": "20.00", "reserved": "0.00", "settled": "4.99", "available": "15.01"},
        )


if __name__ == "__main__":
    unittest.main()
