import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_067 import LedgerError, WorkflowCostLedger


D = Decimal


class _Base(unittest.TestCase):
    def ledger(self, cap="100.00") -> WorkflowCostLedger:
        return WorkflowCostLedger(workflow_cap_usd=cap)

    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced, report)


class TestRounding(_Base):
    def test_hold_rounds_half_up_to_cents(self):
        ledger = self.ledger()
        ledger.reserve("a", "0.005")
        ledger.reserve("b", "1.234")
        ledger.reserve("c", "1.235")
        self.assertEqual(ledger.snapshot().reserved_usd, D("2.48"))
        self.assertEqual(ledger.snapshot().available_usd, D("97.52"))

    def test_sub_cent_positive_hold_rounds_to_zero_and_is_allowed(self):
        ledger = self.ledger()
        ledger.reserve("a", D("0.004"))
        self.assertEqual(ledger.snapshot().reserved_usd, D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_rounds_half_up_to_cents(self):
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.994")  # rounds to 0.99; 0.01 is released
        self.assertEqual(ledger.snapshot().settled_usd, D("0.99"))
        self.assertEqual(ledger.reconcile().released_usd, D("0.01"))
        self.assertBalanced(ledger)

        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.995")  # rounds half-up to 1.00; nothing released
        self.assertEqual(ledger.snapshot().settled_usd, D("1.00"))
        self.assertEqual(ledger.reconcile().released_usd, D("0.00"))
        self.assertBalanced(ledger)

    def test_cap_rounds_half_up_to_cents(self):
        ledger = WorkflowCostLedger(workflow_cap_usd="10.005")
        self.assertEqual(ledger.snapshot().cap_usd, D("10.01"))

    def test_sub_cent_positive_cap_rounds_to_zero(self):
        ledger = WorkflowCostLedger(workflow_cap_usd="0.004")
        self.assertEqual(ledger.snapshot().cap_usd, D("0.00"))

    def test_float_amounts_rejected(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 1.5)
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(workflow_cap_usd=10.0)

    def test_non_finite_and_malformed_rejected(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", True)


class TestNegativeAmounts(_Base):
    def test_negative_fraction_cap_rejected_before_rounding(self):
        # -0.004 rounds to -0.00, which is not below zero; it must still be refused.
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(workflow_cap_usd=D("-0.004"))

    def test_negative_cap_rejected(self):
        with self.assertRaises(LedgerError):
            WorkflowCostLedger(workflow_cap_usd="-1")

    def test_negative_fraction_hold_rejected_and_state_unchanged(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", D("-0.004"))
        self.assertEqual(ledger.audit_log, ())
        ledger.reserve("a", "1.00")  # step id was not consumed by the refusal
        self.assertBalanced(ledger)

    def test_negative_fraction_charge_rejected_and_hold_stays_open(self):
        ledger = self.ledger()
        ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", D("-0.004"))
        self.assertEqual(ledger.snapshot().reserved_usd, D("5.00"))
        self.assertEqual(ledger.snapshot().settled_usd, D("0.00"))
        self.assertBalanced(ledger)
        ledger.settle("a", "5.00")  # still settleable
        self.assertBalanced(ledger)

    def test_negative_whole_amounts_rejected(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")


class TestOverBudget(_Base):
    def test_reservation_past_cap_refused_and_state_unchanged(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", "7.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)

    def test_reservation_exactly_to_cap_allowed(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available_usd, D("0.00"))
        self.assertBalanced(ledger)

    def test_charge_above_hold_refused_when_free_budget_insufficient(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available = 1.00
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
        self.assertEqual(ledger.snapshot(), before)
        self.assertBalanced(ledger)
        ledger.settle("a", "5.00")  # exactly the free budget: accepted
        self.assertBalanced(ledger)
        self.assertEqual(ledger.snapshot().available_usd, D("0.00"))


class TestSettlementAndReconciliation(_Base):
    def test_partial_refund_on_settlement_releases_remainder(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", "10.00")
        self.assertBalanced(ledger)
        snap = ledger.settle("a", "4.00")
        self.assertEqual(snap.settled_usd, D("4.00"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.available_usd, D("16.00"))
        report = ledger.reconcile()
        self.assertEqual(report.released_usd, D("6.00"))
        self.assertTrue(report.balanced)

    def test_charge_exactly_at_hold(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "10.00")
        report = ledger.reconcile()
        self.assertEqual(report.settled_usd, D("10.00"))
        self.assertEqual(report.released_usd, D("0.00"))
        self.assertEqual(report.excess_usd, D("0.00"))
        self.assertTrue(report.balanced)

    def test_charge_above_hold_accepted_and_excess_reconciled(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", "10.00")
        self.assertBalanced(ledger)
        snap = ledger.settle("a", "12.50")  # free budget 10.00 covers excess 2.50
        self.assertEqual(snap.settled_usd, D("12.50"))
        self.assertEqual(snap.available_usd, D("7.50"))
        report = ledger.reconcile()
        self.assertEqual(report.excess_usd, D("2.50"))
        self.assertEqual(report.released_usd, D("0.00"))
        self.assertTrue(report.balanced)
        # holds 10.00 + excess 2.50 == settled 12.50
        self.assertEqual(report.holds_total_usd + report.excess_usd, report.settled_usd)

    def test_release_returns_full_hold(self):
        ledger = self.ledger("20.00")
        ledger.reserve("a", "10.00")
        snap = ledger.release("a")
        self.assertEqual(snap.available_usd, D("20.00"))
        self.assertEqual(ledger.reconcile().released_usd, D("10.00"))
        self.assertBalanced(ledger)

    def test_reconcile_after_every_step_in_mixed_workflow(self):
        ledger = self.ledger("30.00")
        steps = [
            ("reserve", "a", "10.00"),
            ("reserve", "b", "10.00"),
            ("reserve", "c", "5.00"),
            ("settle", "a", "3.00"),       # below
            ("settle", "b", "10.00"),      # exactly at
            ("settle", "c", "6.00"),       # above, free budget 2.00 covers excess 1.00
            ("reserve", "d", "2.00"),      # open
            ("release", "d", None),        # released
            ("reserve", "e", "1.00"),      # still open at the end
        ]
        for op, sid, amount in steps:
            if op == "reserve":
                ledger.reserve(sid, amount)
            elif op == "settle":
                ledger.settle(sid, amount)
            else:
                ledger.release(sid)
            self.assertBalanced(ledger)
        report = ledger.reconcile()
        self.assertEqual(report.holds_total_usd, D("28.00"))
        self.assertEqual(report.excess_usd, D("1.00"))
        self.assertEqual(report.settled_usd, D("19.00"))
        self.assertEqual(report.released_usd, D("9.00"))  # a: 7.00 remainder + d: 2.00
        self.assertEqual(report.open_holds_usd, D("1.00"))
        self.assertTrue(report.balanced)

    def test_zero_charge_releases_whole_hold(self):
        ledger = self.ledger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.reconcile().released_usd, D("5.00"))
        self.assertBalanced(ledger)


class TestInvalidTransitions(_Base):
    def test_duplicate_reservation_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_duplicate_reservation_after_settle_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_refused(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")

    def test_settle_twice_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0.50")
        self.assertBalanced(ledger)

    def test_settle_after_release_refused(self):
        ledger = self.ledger()
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0.00")

    def test_release_unreserved_or_twice_refused(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_blank_step_id_refused(self):
        ledger = self.ledger()
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve(None, "1.00")


class TestSnapshotsAndAudit(_Base):
    def _run(self):
        ledger = self.ledger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "2.00")
        ledger.release("b")
        return ledger

    def test_snapshot_fields(self):
        ledger = self._run()
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, D("10.00"))
        self.assertEqual(snap.reserved_usd, D("0.00"))
        self.assertEqual(snap.settled_usd, D("2.00"))
        self.assertEqual(snap.available_usd, D("8.00"))
        self.assertEqual(
            snap.as_dict(),
            {"cap_usd": "10.00", "reserved_usd": "0.00", "settled_usd": "2.00", "available_usd": "8.00"},
        )

    def test_audit_log_ordered_with_snapshots(self):
        ledger = self._run()
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.event, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")])
        self.assertEqual(log[0].snapshot.reserved_usd, D("4.00"))
        self.assertEqual(log[-1].snapshot, ledger.snapshot())

    def test_refused_operations_not_logged(self):
        ledger = self._run()
        n = len(ledger.audit_log)
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "100.00")
        self.assertEqual(len(ledger.audit_log), n)

    def test_output_is_deterministic(self):
        first = self._run()
        second = self._run()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(first.reconcile(), second.reconcile())

    def test_audit_log_is_read_only_tuple(self):
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
