import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_192 import (
    AuditEntry,
    BalanceSnapshot,
    DagCostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class TestReserveAndSnapshot(unittest.TestCase):
    def test_fresh_ledger_snapshot(self) -> None:
        ledger = DagCostLedger(D("10"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(cap=D("10.00"), reserved=D("0.00"), settled=D("0.00"), available=D("10.00")),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_reserve_reduces_available(self) -> None:
        ledger = DagCostLedger(D("10"))
        self.assertEqual(ledger.reserve("build", D("3.25")), D("3.25"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("3.25"))
        self.assertEqual(snap.available, D("6.75"))
        self.assertEqual(ledger.step_state("build"), "reserved")

    def test_step_id_is_stripped(self) -> None:
        ledger = DagCostLedger(D("5"))
        ledger.reserve("  test  ", D("1"))
        self.assertEqual(ledger.step_state("test"), "reserved")

    def test_reserve_exact_cap_is_allowed(self) -> None:
        ledger = DagCostLedger(D("5.00"))
        ledger.reserve("a", D("5.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_zero_reservation_is_allowed(self) -> None:
        ledger = DagCostLedger(D("5"))
        self.assertEqual(ledger.reserve("a", 0), D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("5.00"))

    def test_int_and_str_amounts(self) -> None:
        ledger = DagCostLedger(10)
        ledger.reserve("a", 2)
        ledger.reserve("b", "3.5")
        self.assertEqual(ledger.snapshot().available, D("4.50"))

    def test_cent_rounding_half_up(self) -> None:
        ledger = DagCostLedger(D("1.005"))
        self.assertEqual(ledger.snapshot().cap, D("1.01"))
        self.assertEqual(ledger.reserve("a", D("0.125")), D("0.13"))
        self.assertEqual(ledger.reserve("b", D("0.004")), D("0.00"))
        self.assertEqual(ledger.snapshot().reserved, D("0.13"))
        self.assertEqual(ledger.snapshot().available, D("0.88"))

    def test_exact_decimal_sums_have_no_float_drift(self) -> None:
        ledger = DagCostLedger(D("1"))
        for i in range(10):
            ledger.reserve(f"s{i}", D("0.10"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))


class TestOverBudgetRefusal(unittest.TestCase):
    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("7"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", D("3.01"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().available, D("3.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("8"))
        ledger.settle("a", D("8"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", D("2.01"))
        ledger.reserve("b", D("2"))
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("2"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", D("2.01"))
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(ledger.snapshot().settled, D("0.00"))

    def test_settle_rounding_can_not_exceed_hold(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("2.00"))
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", D("2.005"))
        self.assertEqual(ledger.settle("a", D("2.001")), D("0.00"))
        self.assertEqual(ledger.snapshot().settled, D("2.00"))


class TestSettlementAndRefund(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4.00"))
        refund = ledger.settle("a", D("2.75"))
        self.assertEqual(refund, D("1.25"))
        snap = ledger.snapshot()
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("0.00"), D("2.75"), D("7.25")))
        self.assertEqual(ledger.step_state("a"), "settled")

    def test_full_charge_gives_no_refund(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        self.assertEqual(ledger.settle("a", D("4")), D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("6.00"))
        actions = [e.action for e in ledger.audit_log]
        self.assertEqual(actions, ["reserve", "settle"])

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        self.assertEqual(ledger.settle("a", 0), D("4.00"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))

    def test_multi_step_workflow_balances(self) -> None:
        ledger = DagCostLedger(D("20"))
        ledger.reserve("fetch", D("5"))
        ledger.reserve("train", D("10"))
        ledger.reserve("report", D("3"))
        ledger.settle("fetch", D("4.10"))
        ledger.release("report")
        ledger.settle("train", D("10"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("14.10"))
        self.assertEqual(snap.available, D("5.90"))
        self.assertEqual(ledger.reconcile(), snap)


class TestReleaseAndInvalidTransitions(unittest.TestCase):
    def test_release_returns_hold_to_budget(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("6"))
        self.assertEqual(ledger.release("a"), D("6.00"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("1"))
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1"))
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_reserving_released_step_again_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("1"))
        ledger.release("a")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", D("1"))

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", D("1"))

    def test_release_unreserved_step_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")

    def test_settle_twice_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("3"))
        ledger.settle("a", D("1"))
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1"))
        self.assertEqual(ledger.snapshot().settled, D("1.00"))

    def test_release_after_settle_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("3"))
        ledger.settle("a", D("1"))
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_settle_after_release_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("3"))
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", D("1"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))


class TestInputValidation(unittest.TestCase):
    def test_negative_cap_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger(D("-1"))

    def test_float_amounts_refused(self) -> None:
        with self.assertRaises(LedgerError):
            DagCostLedger(1.5)  # type: ignore[arg-type]
        ledger = DagCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)  # type: ignore[arg-type]

    def test_bool_amount_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", True)  # type: ignore[arg-type]

    def test_negative_amount_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-0.01"))
        ledger.reserve("b", D("1"))
        with self.assertRaises(LedgerError):
            ledger.settle("b", D("-1"))

    def test_malformed_and_non_finite_amounts_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        for bad in ("abc", "", "NaN", "Infinity", D("NaN")):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)  # type: ignore[arg-type]

    def test_empty_or_blank_step_id_refused(self) -> None:
        ledger = DagCostLedger(D("10"))
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, D("1"))  # type: ignore[arg-type]

    def test_refused_inputs_leave_no_trace(self) -> None:
        ledger = DagCostLedger(D("10"))
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-1"))
        self.assertEqual(ledger.audit_log, ())
        self.assertIsNone(ledger.step_state("a"))


class TestAuditLogAndReconcile(unittest.TestCase):
    def test_audit_entries_are_ordered(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.reserve("b", D("2"))
        ledger.settle("a", D("1.50"))
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", D("4.00")),
                AuditEntry(2, "reserve", "b", D("2.00")),
                AuditEntry(3, "settle", "a", D("1.50")),
                AuditEntry(4, "refund", "a", D("2.50")),
                AuditEntry(5, "release", "b", D("2.00")),
            ),
        )

    def test_full_charge_logs_no_refund_entry(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.settle("a", D("4"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_audit_log_is_a_copy(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("1"))
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        ledger.reserve("b", D("1"))
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log), 2)

    def test_reconcile_matches_records(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.reserve("b", D("3.333"))
        ledger.settle("a", D("3.1"))
        snap = ledger.reconcile()
        self.assertEqual(snap.reserved, D("3.33"))
        self.assertEqual(snap.settled, D("3.10"))
        self.assertEqual(snap.available, D("3.57"))

    def test_reconcile_detects_tampered_log(self) -> None:
        ledger = DagCostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger._log.clear()
        with self.assertRaises(LedgerError):
            ledger.reconcile()

    def test_reconcile_empty_ledger(self) -> None:
        ledger = DagCostLedger(D("7"))
        self.assertEqual(ledger.reconcile().available, D("7.00"))


if __name__ == "__main__":
    unittest.main()
