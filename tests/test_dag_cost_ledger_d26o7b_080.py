import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_080 import (
    BalanceSnapshot,
    DagCostLedger,
    LedgerError,
    to_cents,
)


def snap(cap, reserved, settled, available):
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        available=Decimal(available),
    )


class ReconcileMixin:
    def assertReconciles(self, ledger):
        totals = ledger.reconcile()
        self.assertEqual(totals["balanced"], "true")
        holds = Decimal(totals["holds"]) + Decimal(totals["excess"])
        rest = (
            Decimal(totals["settled"])
            + Decimal(totals["released"])
            + Decimal(totals["still_on_hold"])
        )
        self.assertEqual(holds, rest)


class TestCentRounding(unittest.TestCase, ReconcileMixin):
    def test_to_cents_rounds_half_up(self):
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents("2.5"), Decimal("2.50"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_reserve_rounds_amount_to_cents(self):
        ledger = DagCostLedger("10")
        ledger.reserve("a", "0.105")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.11", "0.00", "9.89"))

    def test_settle_rounds_actual_to_cents(self):
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.004")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "1.00", "9.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("9.00"))

    def test_decimal_sums_are_exact(self):
        ledger = DagCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_float_amounts_are_rejected(self):
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            DagCostLedger(10.0)
        with self.assertRaises(LedgerError):
            to_cents(True)

    def test_non_finite_and_malformed_rejected(self):
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")

    def test_non_string_step_id_rejected(self):
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve(7, "1.00")


class TestNegativeAmounts(unittest.TestCase):
    def test_negative_cap_rejected(self):
        with self.assertRaises(LedgerError):
            DagCostLedger("-1.00")

    def test_negative_reserve_rejected(self):
        ledger = DagCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_settle_rejected(self):
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestPartialRefunds(unittest.TestCase, ReconcileMixin):
    def test_charge_below_hold_refunds_remainder(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "2.50")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "2.50", "7.50"))
        totals = ledger.reconcile()
        self.assertEqual(totals["released"], "1.50")
        self.assertEqual(totals["excess"], "0.00")
        self.assertReconciles(ledger)

    def test_remainder_entry_is_logged(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "2.50")
        actions = [(e.action, e.amount) for e in ledger.audit_log]
        self.assertEqual(
            actions,
            [
                ("reserve", Decimal("4.00")),
                ("settle", Decimal("2.50")),
                ("release_remainder", Decimal("1.50")),
            ],
        )

    def test_zero_charge_refunds_full_hold(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.reconcile()["released"], "3.00")
        self.assertReconciles(ledger)


class TestChargeAtOrAboveHold(unittest.TestCase, ReconcileMixin):
    def test_charge_exactly_at_hold(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "4.00", "6.00"))
        totals = ledger.reconcile()
        self.assertEqual(totals["released"], "0.00")
        self.assertEqual(totals["excess"], "0.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertReconciles(ledger)

    def test_charge_above_hold_accepted_within_free_budget(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "5.25")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "5.25", "4.75"))
        totals = ledger.reconcile()
        self.assertEqual(totals["excess"], "1.25")
        self.assertEqual(totals["released"], "0.00")
        self.assertReconciles(ledger)

    def test_charge_above_hold_reconciles_with_other_open_holds(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "4.50")
        self.assertEqual(ledger.snapshot(), snap("10.00", "3.00", "4.50", "2.50"))
        self.assertReconciles(ledger)
        ledger.release("b")
        self.assertReconciles(ledger)

    def test_charge_above_hold_uses_whole_free_budget(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        # free budget = 10 - 4 - 2 = 4.00, so the excess of 4.00 is allowed
        ledger.settle("a", "8.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_charge_above_hold_beyond_free_budget_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        before = ledger.snapshot()
        log_len = len(ledger.audit_log)
        with self.assertRaises(LedgerError):
            ledger.settle("a", "8.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), log_len)
        # the hold is still open and can still be settled legally
        ledger.settle("a", "4.00")
        self.assertReconciles(ledger)

    def test_excess_cannot_be_counted_twice(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "4.00")
        ledger.settle("a", "6.00")  # excess 2.00, free budget was 2.00
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "4.01")
        ledger.settle("b", "4.00")
        self.assertReconciles(ledger)


class TestOverBudgetRefusal(unittest.TestCase, ReconcileMixin):
    def test_reserve_over_cap_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "0.00", "4.00"))
        self.assertReconciles(ledger)

    def test_reserve_exactly_to_cap_allowed(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertReconciles(ledger)

    def test_settled_spend_counts_against_cap(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "8.01")
        ledger.reserve("b", "8.00")
        self.assertReconciles(ledger)

    def test_rounding_to_cents_checked_against_cap(self):
        ledger = DagCostLedger("1.00")
        ledger.reserve("a", "0.99")
        # 0.005 rounds up to 0.01, which exactly exhausts the budget
        ledger.reserve("b", "0.005")
        ledger.reserve("c", "0.001")  # rounds to 0.00, still allowed
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        with self.assertRaises(LedgerError):
            ledger.reserve("d", "0.01")
        self.assertReconciles(ledger)


class TestInvalidTransitions(unittest.TestCase, ReconcileMixin):
    def test_settle_unreserved_step_refused(self):
        ledger = DagCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_release_unreserved_step_refused(self):
        ledger = DagCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_duplicate_reservation_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_reserve_after_settle_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_reserve_after_release_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_double_settle_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot(), before)

    def test_settle_after_release_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")

    def test_double_release_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_release_after_settle_refused(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")


class TestReleaseAndReconcile(unittest.TestCase, ReconcileMixin):
    def test_release_open_hold_returns_budget(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.release("a")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.reconcile()["released"], "4.00")
        self.assertReconciles(ledger)

    def test_still_open_hold_reconciles(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "1.00")
        totals = ledger.reconcile()
        self.assertEqual(totals["still_on_hold"], "5.00")
        self.assertEqual(totals["holds"], "5.00")
        self.assertReconciles(ledger)

    def test_mixed_workflow_reconciles_after_every_step(self):
        ledger = DagCostLedger("20.00")
        steps = [
            ("reserve", "below", "5.00"),
            ("reserve", "exact", "3.00"),
            ("reserve", "above", "4.00"),
            ("reserve", "open", "2.00"),
            ("reserve", "cancelled", "1.00"),
            ("settle", "below", "3.10"),
            ("settle", "exact", "3.00"),
            ("settle", "above", "4.60"),
            ("release", "cancelled", None),
        ]
        for action, step, amount in steps:
            if action == "reserve":
                ledger.reserve(step, amount)
            elif action == "settle":
                ledger.settle(step, amount)
            else:
                ledger.release(step)
            self.assertReconciles(ledger)
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot, snap("20.00", "2.00", "10.70", "7.30"))
        totals = ledger.reconcile()
        self.assertEqual(totals["holds"], "15.00")
        self.assertEqual(totals["excess"], "0.60")
        self.assertEqual(totals["settled"], "10.70")
        self.assertEqual(totals["released"], "2.90")
        self.assertEqual(totals["still_on_hold"], "2.00")


class TestSnapshotAndAudit(unittest.TestCase):
    def test_snapshot_dict_is_deterministic_strings(self):
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "10.00", "reserved": "1.50", "settled": "0.00", "available": "8.50"},
        )

    def test_audit_log_is_ordered_with_balances(self):
        ledger = DagCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "1.00")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3])
        self.assertEqual([e.action for e in log], ["reserve", "settle", "release_remainder"])
        self.assertEqual(log[0].balances, snap("10.00", "4.00", "0.00", "6.00"))
        self.assertEqual(log[2].balances, snap("10.00", "0.00", "1.00", "9.00"))
        self.assertEqual(log[0].to_dict()["step_id"], "a")
        self.assertEqual(log[0].to_dict()["amount"], "4.00")

    def test_identical_sequences_give_identical_logs(self):
        def run():
            ledger = DagCostLedger("10.00")
            ledger.reserve("a", "3.333")
            ledger.settle("a", "3.335")
            return [e.to_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())

    def test_refused_operations_leave_no_audit_entry(self):
        ledger = DagCostLedger("5.00")
        ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")
        with self.assertRaises(LedgerError):
            ledger.settle("zzz", "1.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve"])


if __name__ == "__main__":
    unittest.main()
