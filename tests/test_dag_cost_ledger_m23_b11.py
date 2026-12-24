import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_b11 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


def _snap(cap, reserved, settled, released, available):
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.0049"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_split_holds_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("100")
        for step in ("a", "b", "c"):
            self.assertEqual(ledger.reserve(step, "33.333"), Decimal("33.33"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("99.99"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.5)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("ten")
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("build", "20.00")
        refund = ledger.settle("build", "12.345")
        self.assertEqual(refund, Decimal("7.65"))
        self.assertEqual(ledger.snapshot(), _snap("50.00", "0.00", "12.35", "7.65", "37.65"))

    def test_exact_settlement_has_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("lint", "4.00")
        self.assertEqual(ledger.settle("lint", "4"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("deploy", "6.50")
        self.assertEqual(ledger.release("deploy"), Decimal("6.50"))
        self.assertEqual(ledger.snapshot(), _snap("10.00", "0.00", "0.00", "6.50", "10.00"))

    def test_refund_frees_budget_for_later_steps(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "9.99")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.02")
        ledger.reserve("b", "0.01")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_refused_reservation_leaves_state_untouched(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        before = (ledger.snapshot(), ledger.audit_log)
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual((ledger.snapshot(), ledger.audit_log), before)

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "2")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("30")
        ledger.reserve("fetch", "10")
        ledger.reserve("train", "15")
        ledger.settle("fetch", "8.50")
        ledger.release("train")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("10.00")),
                ("reserve", "train", Decimal("15.00")),
                ("settle", "fetch", Decimal("8.50")),
                ("release", "fetch", Decimal("1.50")),
                ("release", "train", Decimal("15.00")),
            ],
        )
        self.assertEqual(log[1].snapshot, _snap("30.00", "25.00", "0.00", "0.00", "5.00"))
        self.assertEqual(log[-1].snapshot, ledger.snapshot())
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "30.00",
                "reserved": "0.00",
                "settled": "8.50",
                "released": "16.50",
                "available": "21.50",
            },
        )

    def test_same_operations_give_identical_logs(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("12.5")
            ledger.reserve("x", "4.444")
            ledger.settle("x", "1.115")
            return ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
