import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_017 import (
    BalanceSnapshot,
    DagCostLedger,
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
)


class TestCreation(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = DagCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log(), ())

    def test_cap_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(DagCostLedger("1.005").cap, Decimal("1.01"))
        self.assertEqual(DagCostLedger(5).cap, Decimal("5.00"))

    def test_invalid_caps_rejected(self) -> None:
        for bad in ("0", "-1", "abc", "NaN", "Infinity", 1.5, True, None, ""):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                DagCostLedger(bad)

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(DuplicateStepError, LedgerError))
        self.assertTrue(issubclass(UnknownStepError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestReserve(unittest.TestCase):
    def test_reserve_updates_balances(self) -> None:
        ledger = DagCostLedger("10.00")
        ledger.reserve("extract", "4.00")
        ledger.reserve("load", 3)
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("7.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("3.00"))
        self.assertEqual(ledger.step_state("extract"), "reserved")

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_refused_without_state_change(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "9.99")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.02")
        self.assertEqual(ledger.snapshot().reserved, Decimal("9.99"))
        self.assertEqual(len(ledger.audit_log()), 1)
        with self.assertRaises(UnknownStepError):
            ledger.step_state("b")

    def test_reservation_rounding_can_cause_over_budget(self) -> None:
        ledger = DagCostLedger("1.00")
        ledger.reserve("a", "0.994")  # held as 0.99
        ledger.reserve("b", "0.014")  # held as 0.01, total 1.00 exactly
        ledger.reserve("c", "0.001")  # held as 0.00
        with self.assertRaises(OverBudgetError):
            ledger.reserve("d", "0.005")  # held as 0.01, would be 1.01
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_half_cent_rounds_up(self) -> None:
        ledger = DagCostLedger("1.00")
        ledger.reserve("a", "0.005")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.01"))

    def test_duplicate_step_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve(" a ", "1")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_negative_and_malformed_amounts_rejected(self) -> None:
        ledger = DagCostLedger("10")
        for bad in ("-0.01", "abc", "NaN", "Infinity", 0.5, True, None, ""):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve("x", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_zero_hold_allowed(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("free", "0")
        self.assertEqual(ledger.step_state("free"), "reserved")

    def test_blank_step_id_rejected(self) -> None:
        ledger = DagCostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve(bad, "1")


class TestSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4.00")
        refund = ledger.settle("a", "3.25")
        self.assertEqual(refund, Decimal("0.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("3.25"))
        self.assertEqual(snap.available, Decimal("6.75"))
        self.assertEqual(ledger.released_total, Decimal("0.75"))
        self.assertEqual(ledger.step_state("a"), "settled")

    def test_settle_exact_hold_has_no_refund(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual(ledger.released_total, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.00")
        refund = ledger.settle("a", "0.335")
        self.assertEqual(refund, Decimal("0.66"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.34"))

    def test_settle_zero_refunds_full_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.50")
        self.assertEqual(ledger.settle("a", "0"), Decimal("2.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))

    def test_overrun_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1")

    def test_settle_twice_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_settle_negative_actual_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestRelease(unittest.TestCase):
    def test_release_returns_hold_to_available(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "6")
        self.assertEqual(ledger.release("a"), Decimal("6.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.released_total, Decimal("6.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_release_then_settle_rejected(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_unknown_rejected(self) -> None:
        with self.assertRaises(UnknownStepError):
            DagCostLedger("10").release("nope")

    def test_released_capacity_can_be_reused(self) -> None:
        ledger = DagCostLedger("5")
        ledger.reserve("a", "5")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1")
        ledger.release("a")
        ledger.reserve("b", "5")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))


class TestAuditAndReconcile(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")
        ledger.settle("a", "3.5")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "a", Decimal("4.00")),
                (2, "reserve", "b", Decimal("2.00")),
                (3, "settle", "a", Decimal("3.50")),
                (4, "refund", "a", Decimal("0.50")),
                (5, "release", "b", Decimal("2.00")),
            ],
        )

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = DagCostLedger("1")
        ledger.reserve("a", "1")
        for call in (
            lambda: ledger.reserve("a", "0"),
            lambda: ledger.reserve("b", "0.01"),
            lambda: ledger.settle("zzz", "0"),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reconcile_matches_after_mixed_activity(self) -> None:
        ledger = DagCostLedger("20")
        ledger.reserve("a", "5.125")
        ledger.reserve("b", "7")
        ledger.reserve("c", "3")
        ledger.settle("a", "4.10")
        ledger.release("c")
        snap = ledger.reconcile()
        self.assertEqual(snap.reserved, Decimal("7.00"))
        self.assertEqual(snap.settled, Decimal("4.10"))
        self.assertEqual(snap.available, Decimal("8.90"))
        self.assertEqual(ledger.released_total, Decimal("1.03") + Decimal("3.00"))

    def test_snapshot_is_deterministic(self) -> None:
        def build() -> BalanceSnapshot:
            ledger = DagCostLedger("9.99")
            ledger.reserve("x", "1.11")
            ledger.settle("x", "0.333")
            return ledger.snapshot()

        self.assertEqual(build(), build())
        self.assertEqual(str(build().available), "9.66")


if __name__ == "__main__":
    unittest.main()
