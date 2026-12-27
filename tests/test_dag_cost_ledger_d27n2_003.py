import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27n2_003 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("0.125"), Decimal("0.13"))

    def test_accepts_decimal_and_int(self) -> None:
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_floats_and_bools(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_empty_malformed_and_nonfinite(self) -> None:
        for bad in ("", "   ", "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


class TestLedgerConstruction(unittest.TestCase):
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
        self.assertEqual(ledger.steps(), ())

    def test_invalid_cap_raises(self) -> None:
        for bad in ("-1", 2.0, "", "x"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                WorkflowCostLedger(bad)

    def test_snapshot_is_frozen(self) -> None:
        snap = WorkflowCostLedger("1").snapshot()
        with self.assertRaises(FrozenInstanceError):
            snap.cap = Decimal("2")  # type: ignore[misc]


class TestReserve(unittest.TestCase):
    def test_reserve_updates_balances(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        record = ledger.reserve("extract", "3.333")
        self.assertEqual(record.reserved, Decimal("3.33"))
        self.assertEqual(record.status, "reserved")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("3.33"))
        self.assertEqual(snap.available, Decimal("6.67"))

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "2.50")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.99")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.02")
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.99"))
        self.assertIsNone(
            next((s for s in ledger.steps() if s.step_id == "b"), None)
        )

    def test_duplicate_step_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_valid_reserve_after_refused_one_still_succeeds(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.00")
        record = ledger.reserve("c", "1.00")
        self.assertEqual(record.reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertEqual(
            [e.step_id for e in ledger.audit_log()], ["a", "c"]
        )

    def test_negative_and_malformed_amounts_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("-1", 0.5, "", "abc"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_empty_step_id_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")


class TestSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        record = ledger.settle("fetch", "2.675")
        self.assertEqual(record.status, "settled")
        self.assertEqual(record.settled, Decimal("2.68"))
        self.assertEqual(record.released, Decimal("1.32"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.68"))
        self.assertEqual(snap.available, Decimal("7.32"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.00")
        record = ledger.settle("a", "1.00")
        self.assertEqual(record.released, Decimal("0.00"))
        actions = [e.action for e in ledger.audit_log()]
        self.assertEqual(actions, ["reserve", "settle"])

    def test_settle_zero_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.00")
        record = ledger.settle("a", "0")
        self.assertEqual(record.settled, Decimal("0.00"))
        self.assertEqual(record.released, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))

    def test_settle_over_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.step("a").status, "reserved")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("3")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "0.10")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0.50")

    def test_settle_invalid_amount_refused(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", -0.5)
        with self.assertRaises(LedgerError):
            ledger.settle("a", "")


class TestRelease(unittest.TestCase):
    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("2")
        ledger.reserve("a", "1.50")
        record = ledger.release("a")
        self.assertEqual(record.released, Decimal("1.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("2.00"))

    def test_release_unknown_or_settled_refused(self) -> None:
        ledger = WorkflowCostLedger("2")
        with self.assertRaises(LedgerError):
            ledger.release("nope")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")


class TestReadersAndAudit(unittest.TestCase):
    def test_step_unknown_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("1").step("missing")

    def test_steps_sorted_by_id(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "1")
        ledger.reserve("a", "1")
        self.assertEqual([s.step_id for s in ledger.steps()], ["a", "b"])

    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "2.00")
        ledger.reserve("b", "1.00")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log(),
            (
                AuditEntry(1, "reserve", "a", Decimal("4.00")),
                AuditEntry(2, "settle", "a", Decimal("2.00")),
                AuditEntry(3, "release", "a", Decimal("2.00")),
                AuditEntry(4, "reserve", "b", Decimal("1.00")),
                AuditEntry(5, "release", "b", Decimal("1.00")),
            ),
        )

    def test_refused_operations_leave_no_audit_entry(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log(), ())

    def test_reconcile_holds_after_mixed_activity(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.33")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.11")
        self.assertTrue(ledger.reconcile())
        snap = ledger.snapshot()
        self.assertEqual(snap.available, Decimal("10.00") - Decimal("2.00") - Decimal("1.11"))

    def test_reconcile_empty_ledger(self) -> None:
        self.assertTrue(WorkflowCostLedger("0").reconcile())


if __name__ == "__main__":
    unittest.main()
