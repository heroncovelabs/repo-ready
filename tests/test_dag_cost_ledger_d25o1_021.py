import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o1_021 import (
    AuditEntry,
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.1")), Decimal("0.10"))

    def test_strips_whitespace(self) -> None:
        self.assertEqual(to_cents("  4.5 "), Decimal("4.50"))

    def test_rejects_float_bool_and_blank(self) -> None:
        for bad in (1.5, True, "", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)

    def test_rejects_unparsable_and_non_finite(self) -> None:
        for bad in ("abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestLedgerConstruction(unittest.TestCase):
    def test_cap_is_quantized(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.workflow_cap_usd, Decimal("10.01"))

    def test_negative_or_invalid_cap_rejected(self) -> None:
        for bad in ("-1", -0.5, "x", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                WorkflowCostLedger(bad)

    def test_zero_cap_allowed(self) -> None:
        self.assertEqual(WorkflowCostLedger(0).snapshot()["available"], "0.00")


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "4.00"), Decimal("4.00"))
        refund = ledger.settle("fetch", "2.50")
        self.assertEqual(refund, Decimal("1.50"))
        self.assertEqual(
            ledger.snapshot(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )

    def test_settle_rounds_actual_before_refund(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("train", "10.00")
        refund = ledger.settle("train", "7.333")
        self.assertEqual(refund, Decimal("2.67"))
        self.assertEqual(ledger.snapshot()["settled"], "7.33")
        self.assertEqual(ledger.snapshot()["available"], "2.67")

    def test_full_settlement_has_no_refund(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot()["available"], "0.00")

    def test_zero_actual_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3.25")
        self.assertEqual(ledger.settle("a", 0), Decimal("3.25"))
        self.assertEqual(ledger.snapshot()["available"], "5.00")

    def test_release_frees_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        self.assertEqual(ledger.snapshot()["reserved"], "0.00")
        self.assertEqual(ledger.snapshot()["available"], "5.00")

    def test_step_name_is_stripped(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve(" a ", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")


class TestBudgetRefusal(unittest.TestCase):
    def test_reserve_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot()["reserved"], "6.00")

    def test_reserve_exactly_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot()["available"], "0.00")

    def test_settled_money_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")

    def test_rounding_can_push_over_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "1.006")

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot()["reserved"], "2.00")

    def test_refunded_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "9.00")
        ledger.settle("a", "1.00")
        ledger.reserve("b", "9.00")
        self.assertEqual(ledger.snapshot()["available"], "0.00")


class TestInvalidInputs(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")

    def test_float_amount_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(ValueError):
            ledger.reserve("a", 1.5)

    def test_blank_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_settle_twice_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_release_after_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_reserve_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "2")


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "2.50")
        ledger.reserve("b", "1.00")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", "4.00"),
                AuditEntry(2, "settle", "a", "2.50"),
                AuditEntry(3, "refund", "a", "1.50"),
                AuditEntry(4, "reserve", "b", "1.00"),
                AuditEntry(5, "release", "b", "1.00"),
            ),
        )

    def test_refused_operations_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_no_refund_entry_on_full_settle(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_audit_log_is_snapshot_copy(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1.00")
        log = ledger.audit_log
        ledger.release("a")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log), 2)


class TestSnapshotDeterminism(unittest.TestCase):
    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = WorkflowCostLedger("20.00")
            ledger.reserve("a", "7.10")
            ledger.reserve("b", "3.33")
            ledger.settle("b", "1.005")
            return ledger.snapshot()

        self.assertEqual(run(), run())
        self.assertEqual(
            run(),
            {"cap": "20.00", "reserved": "7.10", "settled": "1.01", "available": "11.89"},
        )


if __name__ == "__main__":
    unittest.main()
