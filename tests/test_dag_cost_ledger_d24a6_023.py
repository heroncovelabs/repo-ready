import json
import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d24a6_023 import (
    DuplicateReservationError,
    InvalidTransitionError,
    OverBudgetError,
    ReconciliationError,
    WorkflowCostLedger,
)


def balances(ledger: WorkflowCostLedger) -> dict:
    return ledger.snapshot().to_dict()


class TestRounding(unittest.TestCase):
    def test_half_cent_rounds_up(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005").amount, Decimal("1.01"))
        self.assertEqual(ledger.reserve("b", "1.004").amount, Decimal("1.00"))
        entry = ledger.settle("a", "0.125")
        self.assertEqual(str(entry.amount), "0.13")
        self.assertEqual(str(entry.released), "0.88")

    def test_cap_rounds_down(self) -> None:
        ledger = WorkflowCostLedger("10.009")
        self.assertEqual(str(ledger.snapshot().cap), "10.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "10.01")

    def test_repeated_cents_are_exact_under_low_caller_precision(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = WorkflowCostLedger("1000.00")
            for index in range(3):
                ledger.reserve(f"s{index}", "333.33")
            ledger.reserve("last", "0.01")
            self.assertEqual(str(ledger.snapshot().reserved), "1000.00")
            self.assertEqual(str(ledger.snapshot().available), "0.00")
            ledger.reconcile()


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        entry = ledger.settle("build", "25.50")
        self.assertEqual(entry.released, Decimal("14.50"))
        self.assertEqual(
            balances(ledger),
            {
                "cap": "100.00",
                "reserved": "0.00",
                "settled": "25.50",
                "released": "14.50",
                "available": "74.50",
            },
        )

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger(50)
        ledger.reserve("a", 20)
        entry = ledger.release("a")
        self.assertEqual((str(entry.amount), str(entry.released)), ("0.00", "20.00"))
        self.assertEqual(str(ledger.snapshot().available), "50.00")

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        before = (balances(ledger), ledger.audit_log())
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")
        self.assertEqual((balances(ledger), ledger.audit_log()), before)
        self.assertEqual(ledger.open_holds(), {"a": Decimal("10.00")})


class TestBudget(unittest.TestCase):
    def test_over_commit_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "5")
        ledger.reserve("b", "3")
        before = (balances(ledger), ledger.audit_log())
        with self.assertRaises(OverBudgetError):
            ledger.reserve("c", "2.01")
        self.assertEqual((balances(ledger), ledger.audit_log()), before)
        ledger.reserve("c", "2.00")
        self.assertEqual(str(ledger.snapshot().available), "0.00")


class TestInvalidInput(unittest.TestCase):
    def test_bad_amounts(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("open", "1")
        for value in ("-1", "-0.001", Decimal("NaN"), "Infinity", "abc", "1e40"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ledger.reserve("a", value)
                with self.assertRaises(ValueError):
                    ledger.settle("open", value)
                with self.assertRaises(ValueError):
                    WorkflowCostLedger(value)
        for value in (1.5, True, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                ledger.reserve("a", value)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_negative_zero_is_plain_zero(self) -> None:
        self.assertEqual(balances(WorkflowCostLedger("-0"))["cap"], "0.00")

    def test_bad_step_ids(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")
        with self.assertRaises(TypeError):
            ledger.reserve(1, "1")


class TestTransitions(unittest.TestCase):
    def test_duplicate_reservation_in_any_state(self) -> None:
        ledger = WorkflowCostLedger("10")
        for step in ("held", "settled", "released"):
            ledger.reserve(step, "1")
        ledger.settle("settled", "1")
        ledger.release("released")
        for step in ("held", "settled", "released"):
            with self.subTest(step=step), self.assertRaises(DuplicateReservationError):
                ledger.reserve(step, "1")

    def test_unreserved_or_closed_step(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("done", "1")
        ledger.settle("done", "1")
        before = (balances(ledger), ledger.audit_log())
        for step in ("done", "missing"):
            with self.subTest(step=step):
                with self.assertRaises(InvalidTransitionError):
                    ledger.settle(step, "1")
                with self.assertRaises(InvalidTransitionError):
                    ledger.release(step)
        self.assertEqual((balances(ledger), ledger.audit_log()), before)


class TestAuditAndReconciliation(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("b", "5")
        ledger.reserve("a", "7")
        ledger.settle("b", "4.25")
        ledger.release("a")
        ledger.reserve("z", "2")
        ledger.reserve("c", "1")
        return ledger

    def test_log_is_ordered_and_deterministic(self) -> None:
        ledger = self._run()
        log = ledger.audit_log()
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5, 6])
        self.assertEqual(
            [(e.action, e.step_id) for e in log[:4]],
            [("reserve", "b"), ("reserve", "a"), ("settle", "b"), ("release", "a")],
        )
        self.assertEqual(str(log[2].balance.available), "8.75")
        self.assertEqual(
            json.dumps([e.to_dict() for e in log]),
            json.dumps([e.to_dict() for e in self._run().audit_log()]),
        )
        self.assertEqual(list(ledger.open_holds()), ["c", "z"])

    def test_reconcile_matches_balances(self) -> None:
        ledger = self._run()
        self.assertEqual(ledger.reconcile(), ledger.snapshot())

    def test_reconcile_detects_tampering(self) -> None:
        ledger = self._run()
        ledger._settled += Decimal("0.01")
        with self.assertRaises(ReconciliationError):
            ledger.reconcile()


if __name__ == "__main__":
    unittest.main()
