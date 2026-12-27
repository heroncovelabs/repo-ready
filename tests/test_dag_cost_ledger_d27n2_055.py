import dataclasses
import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_055 import (
    AuditEntry,
    BalanceSnapshot,
    DagCostLedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_accepts_int_str_and_decimal(self) -> None:
        self.assertEqual(to_cents(5), Decimal("5.00"))
        self.assertEqual(to_cents("12.5"), Decimal("12.50"))
        self.assertEqual(to_cents(Decimal("0.1")), Decimal("0.10"))

    def test_exact_cent_rounding_of_trailing_zeros(self) -> None:
        self.assertEqual(to_cents("3.10"), Decimal("3.10"))
        self.assertEqual(to_cents("0.00"), Decimal("0.00"))

    def test_whole_cent_strings_keep_exact_value(self) -> None:
        self.assertEqual(to_cents("0.07"), Decimal("0.07"))
        self.assertEqual(to_cents("1234.56"), Decimal("1234.56"))

    def test_rejects_more_than_two_places(self) -> None:
        for bad in ("1.001", "0.005", Decimal("2.125")):
            with self.subTest(bad=bad), self.assertRaises(DagCostLedgerError):
                to_cents(bad)

    def test_rejects_float_bool_and_empty(self) -> None:
        for bad in (0.1, True, "", "   "):
            with self.subTest(bad=bad), self.assertRaises(DagCostLedgerError):
                to_cents(bad)

    def test_rejects_malformed_and_non_finite(self) -> None:
        for bad in ("abc", "NaN", "Infinity", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(DagCostLedgerError):
                to_cents(bad)


class TestLedgerConstruction(unittest.TestCase):
    def test_cap_must_be_positive(self) -> None:
        for bad in (0, "0.00", "-1", None):
            with self.subTest(bad=bad), self.assertRaises(DagCostLedgerError):
                WorkflowCostLedger(bad)

    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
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


class TestReserve(unittest.TestCase):
    def test_reserve_updates_balances(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        self.assertEqual(ledger.reserve("build", "4.25"), Decimal("4.25"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("4.25"))
        self.assertEqual(snap.available, Decimal("5.75"))

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        ledger.reserve("b", "0.40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("b", "0.41")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.60"))

    def test_valid_reserve_after_refused_one_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.90")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("b", "0.20")
        self.assertEqual(ledger.reserve("b", "0.10"), Decimal("0.10"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_duplicate_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "1")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve(" build ", "1")

    def test_negative_and_zero_amounts_are_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("-1", "0", "0.00"):
            with self.subTest(bad=bad), self.assertRaises(DagCostLedgerError):
                ledger.reserve("x", bad)

    def test_invalid_step_names_are_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(DagCostLedgerError):
                ledger.reserve(bad, "1")


class TestSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("train", "5.00")
        refund = ledger.settle("train", "3.33")
        self.assertEqual(refund, Decimal("1.67"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("3.33"))
        self.assertEqual(snap.available, Decimal("6.67"))

    def test_settle_at_zero_refunds_everything(self) -> None:
        ledger = WorkflowCostLedger("2")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "0"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_settle_exact_hold_has_no_refund_entry(self) -> None:
        ledger = WorkflowCostLedger("2")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        actions = [e.action for e in ledger.audit_log()]
        self.assertEqual(actions, ["reserve", "settle"])

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "1.01")

    def test_negative_actual_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "-0.01")

    def test_settling_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("ghost", "1")

    def test_double_settlement_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "0.50")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "0.10")

    def test_settle_after_release_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(DagCostLedgerError):
            ledger.settle("a", "0.10")


class TestRelease(unittest.TestCase):
    def test_release_frees_the_hold(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.50")
        self.assertEqual(ledger.release("a"), Decimal("2.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("3.00"))

    def test_release_unknown_or_twice_is_refused(self) -> None:
        ledger = WorkflowCostLedger("3")
        with self.assertRaises(DagCostLedgerError):
            ledger.release("missing")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(DagCostLedgerError):
            ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_with_refund(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "1.25")
        log = ledger.audit_log()
        self.assertEqual(
            log,
            (
                AuditEntry(1, "reserve", "a", Decimal("4.00"), "hold placed"),
                AuditEntry(2, "settle", "a", Decimal("1.25"), "charged"),
                AuditEntry(
                    3, "refund", "a", Decimal("2.75"), "unused remainder released"
                ),
            ),
        )

    def test_release_is_logged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "1")
        ledger.release("b")
        self.assertEqual(
            [(e.sequence, e.action) for e in ledger.audit_log()],
            [(1, "reserve"), (2, "release")],
        )

    def test_refused_operations_leave_no_entry(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(DagCostLedgerError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_a_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "0.5")
        self.assertIsInstance(ledger.audit_log(), tuple)
        self.assertEqual(len(ledger.audit_log()), 1)


class TestReconcile(unittest.TestCase):
    def test_reconcile_matches_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "2.10")
        ledger.release("b")
        self.assertEqual(
            ledger.reconcile(),
            {
                "reserved": Decimal("0.00"),
                "settled": Decimal("2.10"),
                "available": Decimal("7.90"),
            },
        )

    def test_reconcile_with_open_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.00")
        result = ledger.reconcile()
        self.assertEqual(result["reserved"], Decimal("4.00"))
        self.assertEqual(result["available"], Decimal("6.00"))


class TestSnapshotImmutability(unittest.TestCase):
    def test_snapshot_is_frozen(self) -> None:
        snap = WorkflowCostLedger("1").snapshot()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.cap = Decimal("2")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
