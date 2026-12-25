import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_092 import (
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    replay,
)


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_partial_settle_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "4.00"), Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))
        remainder = ledger.settle("fetch", "2.50")
        self.assertEqual(remainder, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.released, Decimal("1.50"))
        self.assertEqual(snap.available, Decimal("7.50"))
        self.assertEqual(ledger.step_state("fetch"), "settled")

    def test_full_settle_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", "3"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_zero_actual_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.75")
        self.assertEqual(ledger.settle("a", 0), Decimal("0.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("1.00"))

    def test_hold_reserved_and_not_available_until_settled(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("c", "0.01")
        ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        ledger.reserve("c", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        self.assertEqual(ledger.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(ledger.settle("a", "0.004"), Decimal("0.13"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("1.00"))

    def test_rounded_hold_counts_against_budget(self) -> None:
        ledger = WorkflowCostLedger("0.20")
        ledger.reserve("a", "0.104")  # rounds to 0.10
        self.assertEqual(ledger.snapshot().available, Decimal("0.10"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.11")

    def test_sum_of_cent_values_is_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.10")
        ledger.reserve("c", "0.10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.1)

    def test_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(True)

    def test_snapshot_renders_two_decimal_strings(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", "2.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {
                "cap": "10.00",
                "reserved": "2.50",
                "settled": "0.00",
                "released": "0.00",
                "available": "7.50",
            },
        )


class TestOverBudget(unittest.TestCase):
    def test_reserve_over_cap_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reserve_exactly_available_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_reserve_above_cap_on_empty_ledger(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "1.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_duplicate_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "0.50")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log(), ())

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(ValueError):
            WorkflowCostLedger(-1)
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.01")

    def test_malformed_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        for bad in ("abc", "NaN", "Infinity", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_blank_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger(10)
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1.00")  # type: ignore[arg-type]

    def test_step_id_is_stripped(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("  build ", "1.00")
        self.assertEqual(ledger.step_state("build"), "reserved")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("build", "1.00")

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(DuplicateStepError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "2.50")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3])
        self.assertEqual([e.action for e in log], ["reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "a", "a"])
        self.assertEqual(log[0].amount, Decimal("4.00"))
        self.assertEqual(log[0].balance_available, Decimal("6.00"))
        self.assertEqual(log[1].amount, Decimal("2.50"))
        self.assertEqual(log[1].balance_available, Decimal("7.50"))
        self.assertEqual(log[2].amount, Decimal("1.50"))
        self.assertEqual(log[2].balance_available, Decimal("7.50"))

    def test_no_release_entry_when_nothing_refunded(self) -> None:
        ledger = WorkflowCostLedger(10)
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger(1)
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_a_copy(self) -> None:
        ledger = WorkflowCostLedger(1)
        ledger.reserve("a", "0.50")
        self.assertEqual(len(ledger.audit_log()), 1)
        self.assertIsInstance(ledger.audit_log(), tuple)

    def test_reconcile_balances(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.25")
        snap = ledger.reconcile()
        self.assertEqual(snap.reserved, Decimal("2.00"))
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.released, Decimal("1.75"))
        self.assertEqual(snap.available, Decimal("6.75"))

    def test_snapshot_is_deterministic_and_frozen_in_time(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        first = ledger.snapshot()
        self.assertEqual(first, ledger.snapshot())
        ledger.settle("a", "1.00")
        self.assertEqual(first.available, Decimal("7.00"))
        self.assertEqual(first.reserved, Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("9.00"))

    def test_unknown_step_state_is_none(self) -> None:
        self.assertIsNone(WorkflowCostLedger(1).step_state("nope"))


class TestReplay(unittest.TestCase):
    def test_replay_applies_operations_in_order(self) -> None:
        ledger = replay(
            "5.00",
            [("reserve", "a", "2.00"), ("settle", "a", "0.50"), ("reserve", "b", "1.00")],
        )
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.50"))
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.released, Decimal("1.50"))
        self.assertEqual(snap.available, Decimal("3.50"))

    def test_replay_unknown_action_raises(self) -> None:
        with self.assertRaises(ValueError):
            replay(5, [("refund", "a", "1.00")])


if __name__ == "__main__":
    unittest.main()
