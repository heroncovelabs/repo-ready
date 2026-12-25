import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o4_117 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestAmounts(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        ledger.reserve("a", "0.105")
        ledger.reserve("b", Decimal("0.104"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.21"))
        self.assertEqual(ledger.snapshot().available, Decimal("9.80"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", Decimal("-1"))

    def test_rejects_float_bool_and_non_numeric(self) -> None:
        for bad in (1.5, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                WorkflowCostLedger(bad)


class TestReservations(unittest.TestCase):
    def test_refuses_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        ledger.reserve("b", "3")

    def test_rejects_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("a", "5.00")
        snap = ledger.settle("a", "3.47")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("20.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("3.47"),
                available=Decimal("16.53"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.53"))

    def test_release_cancels_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2.50")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("2.50"))

    def test_rejects_settling_unreserved_step(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_rejects_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_rejects_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestAudit(unittest.TestCase):
    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "4")
            ledger.settle("fetch", "2.25")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.25", "available": "7.75"},
        )

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
