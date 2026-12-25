import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_141 import (
    BalanceSnapshot,
    CostLedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(" 1.1 "), Decimal("1.10"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_negative_non_finite_and_non_decimal_amounts(self) -> None:
        for bad in ("-0.01", Decimal("-1"), -5, "NaN", "Infinity", "abc", "", 0.1, True, None):
            with self.subTest(bad=bad), self.assertRaises(CostLedgerError):
                to_cents(bad)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_cent_rounding_keeps_balances_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.99", "0.00", "0.00", "0.01"))
        for step in ("a", "b", "c"):
            ledger.settle(step, "0.3333")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "0.99", "0.00", "0.01"))

    def test_settlement_releases_partial_remainder(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "4.00")
        result = ledger.settle("fetch", "2.45")
        self.assertEqual(result, snap("10.00", "0.00", "2.45", "1.55", "7.55"))
        self.assertEqual(ledger.step_state("fetch"), StepState.SETTLED)
        actions = [(e.action, e.step_id, e.amount) for e in ledger.audit_log[-2:]]
        self.assertEqual(
            actions,
            [("settle", "fetch", Decimal("2.45")), ("release", "fetch", Decimal("1.55"))],
        )

    def test_exact_settlement_emits_no_release(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "5")
        ledger.settle("s", "5.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["open", "reserve", "settle"])
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("s", "2")
        self.assertEqual(ledger.release("s"), snap("3.00", "0.00", "0.00", "2.00", "3.00"))
        self.assertEqual(ledger.step_state("s"), StepState.RELEASED)

    def test_refuses_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.settle("a", "5.00")
        before = ledger.snapshot()
        log_length = len(ledger.audit_log)
        with self.assertRaisesRegex(CostLedgerError, "exceeds available budget"):
            ledger.reserve("b", "5.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), log_length)
        self.assertIsNone(ledger.step_state("b"))
        ledger.reserve("b", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_settling_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaisesRegex(CostLedgerError, "exceeds its hold"):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.step_state("a"), StepState.HELD)

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(CostLedgerError, "unreserved"):
            ledger.settle("missing", "1")
        with self.assertRaisesRegex(CostLedgerError, "unreserved"):
            ledger.release("missing")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already settled"):
            ledger.release("a")
        with self.assertRaisesRegex(CostLedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaisesRegex(CostLedgerError, "already released"):
            ledger.settle("b", "0")

    def test_rejects_negative_amounts_and_bad_step_ids(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-1")
        for bad in ("", "  ", None):
            with self.subTest(bad=bad), self.assertRaises(CostLedgerError):
                ledger.reserve(bad, "1")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("plan", "5")
            ledger.reserve("build", "8.50")
            ledger.settle("plan", "3.25")
            ledger.release("build")
            return ledger

        ledger = run()
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], list(range(1, len(log) + 1)))
        self.assertEqual(
            [(e.action, e.step_id, str(e.amount)) for e in log],
            [
                ("open", "", "20.00"),
                ("reserve", "plan", "5.00"),
                ("reserve", "build", "8.50"),
                ("settle", "plan", "3.25"),
                ("release", "plan", "1.75"),
                ("release", "build", "8.50"),
            ],
        )
        self.assertEqual(log[-1].snapshot, ledger.snapshot())
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.25",
                "released": "10.25",
                "available": "16.75",
            },
        )
        self.assertEqual(run().audit_log, log)
        for entry in log:
            self.assertIsInstance(entry.amount, Decimal)
            for value in entry.snapshot.as_dict().values():
                self.assertEqual(Decimal(value), Decimal(value).quantize(Decimal("0.01")))


if __name__ == "__main__":
    unittest.main()
