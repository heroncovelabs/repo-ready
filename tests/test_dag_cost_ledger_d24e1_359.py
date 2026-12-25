import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_359 import (
    RELEASED,
    RESERVED,
    SETTLED,
    BalanceSnapshot,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_repeated_small_charges_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"step-{i}", "0.10")
            ledger.settle(f"step-{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_cap_is_rounded(self) -> None:
        self.assertEqual(WorkflowCostLedger("9.999").workflow_cap_usd, Decimal("10.00"))

    def test_rejects_floats_and_non_numbers(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "40.00")
        entry = ledger.settle("fetch", "12.345")
        self.assertEqual(entry.amount, Decimal("12.35"))
        self.assertEqual(entry.released, Decimal("27.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("12.35"),
                released=Decimal("27.65"),
                available=Decimal("87.65"),
            ),
        )
        self.assertEqual(ledger.step_state("fetch"), SETTLED)

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5").released, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("4.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), RELEASED)

    def test_refund_frees_budget_for_later_steps(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        ledger.reserve("b", "7")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("50")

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

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "2")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        for action in (
            lambda: self.ledger.settle("a", "1"),
            lambda: self.ledger.release("a"),
            lambda: self.ledger.settle("b", "1"),
            lambda: self.ledger.release("b"),
        ):
            with self.assertRaises(LedgerError):
                action()


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_with_post_operation_balances(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id) for e in log],
            [
                (1, "reserve", "a"),
                (2, "reserve", "b"),
                (3, "settle", "a"),
                (4, "release", "b"),
            ],
        )
        self.assertEqual(
            [e.balance.available for e in log],
            [Decimal("12.00"), Decimal("7.00"), Decimal("8.50"), Decimal("13.50")],
        )
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_snapshot_dict_is_deterministic(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "3.1")
        self.assertEqual(
            list(ledger.snapshot().to_dict().items()),
            [
                ("cap", "20.00"),
                ("reserved", "3.10"),
                ("settled", "0.00"),
                ("released", "0.00"),
                ("available", "16.90"),
            ],
        )

    def test_audit_log_is_read_only_view(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
