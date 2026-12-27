import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_117 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("1.1")), Decimal("1.10"))

    def test_rejects_floats_negative_and_invalid(self) -> None:
        for bad in (0.1, True, None, "-0.01", "abc", "NaN", "Infinity", -1):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_cent_rounding_keeps_balances_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(3):
            ledger.reserve(f"step-{i}", "0.333")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))
        ledger.reserve("step-3", "0.005")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_releases_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("plan", "2.50")
        released = ledger.settle("plan", "1.7349")
        self.assertEqual(released, Decimal("0.77"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "5.00",
                "reserved": "0.00",
                "settled": "1.73",
                "released": "0.77",
                "available": "3.27",
            },
        )
        self.assertEqual(ledger.step_state("plan"), "settled")

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1.25")
        self.assertEqual(ledger.release("a"), Decimal("1.25"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("1.25"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_over_budget_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.51")
        self.assertIsNone(ledger.step_state("b"))
        ledger.reserve("b", "1.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_refused_operations_leave_state_untouched(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        before = (ledger.snapshot(), ledger.audit_log)
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual((ledger.snapshot(), ledger.audit_log), before)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_rejects_float_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "4")
            ledger.settle("fetch", "2.40")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("3.00")),
                ("reserve", "build", Decimal("4.00")),
                ("settle", "fetch", Decimal("2.40")),
                ("release", "fetch", Decimal("0.60")),
                ("release", "build", Decimal("4.00")),
            ],
        )
        self.assertEqual(
            [e.snapshot.available for e in log],
            [Decimal("7.00"), Decimal("3.00"), Decimal("3.60"), Decimal("3.60"), Decimal("7.60")],
        )
        self.assertEqual(log[-1].snapshot, first.snapshot())


if __name__ == "__main__":
    unittest.main()
