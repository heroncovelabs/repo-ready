import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_b11 import (
    BalanceSnapshot,
    CostLedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents(0.1)
        with self.assertRaises(TypeError):
            to_cents(True)

    def test_rejects_negative_invalid_and_non_finite(self) -> None:
        for value in ("-0.01", "abc", "NaN", "Infinity"):
            with self.subTest(value=value), self.assertRaises(CostLedgerError):
                to_cents(value)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_reserve_and_settle_with_cent_rounding(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.335")
        ledger.reserve("b", "3.334")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("6.67"))
        self.assertEqual(snap.available, Decimal("3.33"))
        ledger.settle("a", "3.335")
        ledger.settle("b", "3.33")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("6.67"),
                released=Decimal("0.00"),
                available=Decimal("3.33"),
            ),
        )

    def test_partial_refund_on_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "1.25")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.released, Decimal("2.75"))
        self.assertEqual(snap.available, Decimal("3.75"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("2.75"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2")
        snap = ledger.release("lint")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(snap.released, Decimal("2.00"))

    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "0.41")
        self.assertEqual(ledger.snapshot().available, Decimal("0.40"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "0.40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-1")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.release("a")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("", "1")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("test", "8.50")
            ledger.settle("fetch", "4.99")
            ledger.release("test")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "test"), ("settle", "fetch"), ("release", "test")],
        )
        self.assertEqual(
            log[2].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "8.50",
                "settled": "4.99",
                "released": "0.01",
                "available": "6.51",
            },
        )
        self.assertEqual(log[3].balance.available, Decimal("15.01"))


if __name__ == "__main__":
    unittest.main()
