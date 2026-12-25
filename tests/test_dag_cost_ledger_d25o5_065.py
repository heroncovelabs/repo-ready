import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_065 import (
    AuditEntry,
    BalanceSnapshot,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("0.125"), Decimal("0.13"))
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (1.5, True, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("abc", "", "  ", "-0.01", "NaN", "Infinity", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestWorkflowCostLedgerBasics(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )

    def test_rejects_invalid_cap(self) -> None:
        for bad in ("0", "-1", 2.5, "abc", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                WorkflowCostLedger(bad)

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("build", "4.00"), Decimal("6.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))
        released = ledger.settle("build", "2.50")
        self.assertEqual(released, Decimal("1.50"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.50"),
                available=Decimal("7.50"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))

    def test_zero_settlement_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "0"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_exact_cent_rounding_on_charges(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "0.345")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.35"))
        self.assertEqual(ledger.settle("a", "0.335"), Decimal("0.01"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.34"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.66"))

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "1.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_sums_are_exact_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestRefusals(unittest.TestCase):
    def test_over_budget_reserve_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(ValueError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_over_budget_counts_settled_spend(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(ValueError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.reserve("b", "1.00"), Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.open_holds(), {"a": Decimal("1.00")})

    def test_negative_amounts_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-0.01")

    def test_malformed_amounts_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in (0.5, "x", "NaN"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(ValueError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_empty_step_name_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")


class TestAuditAndReconciliation(unittest.TestCase):
    def test_audit_log_is_ordered_with_exact_entries(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "2.50")
        log = ledger.audit_log()
        self.assertEqual(
            log,
            (
                AuditEntry(1, "reserve", "a", Decimal("4.00"), Decimal("0.00"), Decimal("6.00")),
                AuditEntry(2, "reserve", "b", Decimal("3.00"), Decimal("0.00"), Decimal("3.00")),
                AuditEntry(3, "settle", "a", Decimal("2.50"), Decimal("1.50"), Decimal("4.50")),
            ),
        )

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "2")
        with self.assertRaises(ValueError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log(), ())

    def test_audit_log_is_a_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log(), tuple)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_open_holds_and_settled_charges_sorted(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("zeta", "1")
        ledger.reserve("alpha", "2")
        ledger.settle("zeta", "0.50")
        self.assertEqual(list(ledger.open_holds()), ["alpha"])
        self.assertEqual(ledger.open_holds(), {"alpha": Decimal("2.00")})
        self.assertEqual(ledger.settled_charges(), {"zeta": Decimal("0.50")})

    def test_reconcile_matches_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1.25")
        snap = ledger.reconcile()
        self.assertEqual(snap, ledger.snapshot())
        self.assertEqual(snap.cap, snap.reserved + snap.settled + snap.available)
        self.assertEqual(snap.available, Decimal("6.75"))

    def test_snapshot_is_deterministic(self) -> None:
        first = WorkflowCostLedger("10")
        second = WorkflowCostLedger("10")
        for ledger in (first, second):
            ledger.reserve("a", "1.111")
            ledger.settle("a", "0.5")
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log(), second.audit_log())


if __name__ == "__main__":
    unittest.main()
