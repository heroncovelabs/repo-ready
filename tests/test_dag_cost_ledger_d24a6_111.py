import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_111 import (
    BalanceSnapshot,
    BudgetExceededError,
    InvalidTransitionError,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_exact_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("fetch", "0.125")
        ledger.reserve("build", Decimal("0.334"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.46"))
        self.assertEqual(snap.available, Decimal("9.55"))
        self.assertEqual(str(snap.reserved), "0.46")

    def test_many_small_charges_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_floats_and_bad_values_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("ten")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("train", "40.00")
        snap = ledger.settle("train", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.step_state("train"), "settled")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.50")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.50"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_charge_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused_and_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "7.00")
        ledger.reserve("b", "3.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("c", "0.01")

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_terminal_states_reject_further_operations(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        for action in (lambda: ledger.settle("a", "1"), lambda: ledger.release("a"),
                       lambda: ledger.settle("b", "1"), lambda: ledger.release("b")):
            with self.assertRaises(InvalidTransitionError):
                action()

    def test_errors_share_ledger_base(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("50")
            ledger.reserve("extract", "10")
            ledger.reserve("load", "15")
            ledger.settle("extract", "7.25")
            ledger.release("load")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "extract", Decimal("10.00"), Decimal("0.00")),
                ("reserve", "load", Decimal("15.00"), Decimal("0.00")),
                ("settle", "extract", Decimal("7.25"), Decimal("2.75")),
                ("release", "load", Decimal("0.00"), Decimal("15.00")),
            ],
        )
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "50.00",
                "reserved": "0.00",
                "settled": "7.25",
                "released": "17.75",
                "available": "42.75",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
