import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_029 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.1")
        ledger.reserve("b", "0.2")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("abc")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.555")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.56"),
                released=Decimal("12.44"),
                available=Decimal("72.44"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)
        actions = [(e.action, e.amount) for e in ledger.audit_log]
        self.assertEqual(
            actions,
            [
                ("reserve", Decimal("40.00")),
                ("settle", Decimal("27.56")),
                ("release_remainder", Decimal("12.44")),
            ],
        )

    def test_exact_settlement_has_no_remainder_entry(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_empty_step_id_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("10").reserve("", "1")

    def test_settle_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_settle_or_release_twice_is_refused(self) -> None:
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


class TestDeterminism(unittest.TestCase):
    def _run(self) -> list[dict[str, object]]:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("fetch", "10")
        ledger.reserve("train", "30")
        ledger.settle("fetch", "7.25")
        ledger.release("train")
        return [entry.to_dict() for entry in ledger.audit_log]

    def test_audit_log_is_ordered_and_repeatable(self) -> None:
        log = self._run()
        self.assertEqual(log, self._run())
        self.assertEqual([e["sequence"] for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [e["action"] for e in log],
            ["reserve", "reserve", "settle", "release_remainder", "release"],
        )
        self.assertEqual(
            log[-1]["snapshot"],
            {
                "cap": "50.00",
                "reserved": "0.00",
                "settled": "7.25",
                "released": "32.75",
                "available": "42.75",
            },
        )

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
