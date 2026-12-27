import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_053 import CostLedger, LedgerError


def D(value: str) -> Decimal:
    return Decimal(value)


class LedgerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = CostLedger("100.00")

    def assertReconciled(self, ledger: CostLedger | None = None) -> None:
        report = (ledger or self.ledger).reconcile()
        self.assertTrue(
            report.balanced,
            f"holds {report.holds} + excess {report.excess} != "
            f"settled {report.settled} + released {report.released} + on_hold {report.on_hold}",
        )


class TestSnapshotAndCap(LedgerTestCase):
    def test_initial_snapshot(self) -> None:
        snap = self.ledger.snapshot()
        self.assertEqual(snap.to_dict(), {
            "cap": "100.00", "reserved": "0.00", "settled": "0.00", "available": "100.00",
        })
        self.assertTrue(all(isinstance(v, Decimal) for v in (snap.cap, snap.reserved, snap.settled, snap.available)))
        self.assertEqual(self.ledger.audit_log, ())
        self.assertReconciled()

    def test_cap_accepts_int_and_str(self) -> None:
        self.assertEqual(CostLedger(50).snapshot().cap, D("50.00"))
        self.assertEqual(CostLedger("50").snapshot().cap, D("50.00"))

    def test_cap_rejects_float_negative_and_nonfinite(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger(10.5)
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        with self.assertRaises(LedgerError):
            CostLedger("NaN")
        with self.assertRaises(LedgerError):
            CostLedger("not money")

    def test_zero_cap_is_allowed(self) -> None:
        ledger = CostLedger(0)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.01")


class TestExactCentRounding(LedgerTestCase):
    def test_reserve_rounds_half_up_to_cents(self) -> None:
        snap = self.ledger.reserve("a", "10.005")
        self.assertEqual(snap.reserved, D("10.01"))
        self.assertEqual(snap.available, D("89.99"))

    def test_rounding_half_up_not_bankers(self) -> None:
        self.ledger.reserve("a", "0.015")
        self.assertEqual(self.ledger.snapshot().reserved, D("0.02"))
        self.ledger.reserve("b", "0.025")
        self.assertEqual(self.ledger.snapshot().reserved, D("0.05"))

    def test_settle_rounds_actual_to_cents(self) -> None:
        self.ledger.reserve("a", "10.00")
        snap = self.ledger.settle("a", "3.335")
        self.assertEqual(snap.settled, D("3.34"))
        self.assertEqual(snap.available, D("96.66"))
        self.assertEqual(self.ledger.audit_log[-1].released, D("6.66"))
        self.assertReconciled()

    def test_float_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", float("nan"))
        self.assertEqual(self.ledger.snapshot().reserved, D("0.00"))

    def test_snapshot_values_are_decimal_strings_deterministic(self) -> None:
        self.ledger.reserve("a", "1.10")
        self.ledger.settle("a", "0.30")
        self.assertEqual(self.ledger.snapshot().to_dict()["available"], "99.70")


class TestPartialRefundOnSettlement(LedgerTestCase):
    def test_charge_below_hold_refunds_remainder(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.assertReconciled()
        snap = self.ledger.settle("a", "25.00")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("25.00"))
        self.assertEqual(snap.available, D("75.00"))
        self.assertReconciled()

    def test_charge_exactly_at_hold_refunds_nothing(self) -> None:
        self.ledger.reserve("a", "40.00")
        snap = self.ledger.settle("a", "40.00")
        self.assertEqual(snap.settled, D("40.00"))
        self.assertEqual(snap.available, D("60.00"))
        self.assertEqual(self.ledger.audit_log[-1].released, D("0.00"))
        self.assertReconciled()

    def test_zero_actual_refunds_full_hold(self) -> None:
        self.ledger.reserve("a", "40.00")
        snap = self.ledger.settle("a", "0")
        self.assertEqual(snap.available, D("100.00"))
        self.assertEqual(self.ledger.audit_log[-1].released, D("40.00"))
        self.assertReconciled()

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.ledger.reserve("b", "10.00")  # free: 50.00
        self.assertReconciled()
        snap = self.ledger.settle("a", "45.00")  # excess 5.00 <= free 50.00
        self.assertEqual(snap.reserved, D("10.00"))
        self.assertEqual(snap.settled, D("45.00"))
        self.assertEqual(snap.available, D("45.00"))
        entry = self.ledger.audit_log[-1]
        self.assertEqual((entry.released, entry.excess), (D("0.00"), D("5.00")))
        self.assertReconciled()

    def test_excess_reconciles_after_settle_and_after_other_steps(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.ledger.settle("a", "45.00")
        self.assertReconciled()
        self.ledger.reserve("b", "20.00")
        self.assertReconciled()
        self.ledger.release("b")
        self.assertReconciled()

    def test_excess_draws_only_on_budget_free_before_settlement(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.ledger.reserve("b", "50.00")  # available 10.00
        # The hold of "a" is not free budget: an excess of 10.01 is refused.
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "50.01")
        self.assertReconciled()
        snap = self.ledger.settle("a", "50.00")  # excess 10.00 == free 10.00
        self.assertEqual(snap.available, D("0.00"))
        self.assertEqual(snap.settled, D("50.00"))
        self.assertReconciled()

    def test_overage_on_zero_free_budget_refused(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.ledger.reserve("b", "60.00")  # available 0
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "40.01")
        self.assertEqual(self.ledger.snapshot().available, D("0.00"))
        self.assertReconciled()


class TestOverBudgetRefusal(LedgerTestCase):
    def test_reserve_over_cap_refused(self) -> None:
        self.ledger.reserve("a", "60.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("b", "40.01")
        self.assertIsNone(self.ledger.step_state("b"))
        self.assertEqual(self.ledger.snapshot().reserved, D("60.00"))
        self.assertReconciled()

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        self.ledger.reserve("a", "60.00")
        snap = self.ledger.reserve("b", "40.00")
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciled()

    def test_reserve_counts_settled_spend(self) -> None:
        self.ledger.reserve("a", "10.00")
        self.ledger.settle("a", "10.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("b", "90.01")
        self.ledger.reserve("b", "90.00")
        self.assertReconciled()

    def test_excess_refused_when_free_budget_insufficient(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.ledger.reserve("b", "55.00")  # available 5.00
        before = self.ledger.snapshot()
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "45.01")  # excess 5.01 > free 5.00 (40 back + 5)
        self.assertEqual(self.ledger.snapshot(), before)
        self.assertEqual(self.ledger.step_state("a"), "reserved")
        self.assertEqual(len(self.ledger.audit_log), 2)
        self.assertReconciled()

    def test_excess_exactly_covered_is_accepted(self) -> None:
        self.ledger.reserve("a", "40.00")
        self.ledger.reserve("b", "55.00")
        snap = self.ledger.settle("a", "45.00")  # excess 5.00 == free 5.00
        self.assertEqual(snap.available, D("0.00"))
        self.assertReconciled()


class TestInvalidInputs(LedgerTestCase):
    def test_negative_reservation_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.assertIsNone(self.ledger.step_state("a"))
        self.assertReconciled()

    def test_negative_reservation_rounding_to_zero_is_not_negative(self) -> None:
        # -0.004 rounds half-up to -0.00, which is zero, not negative.
        self.ledger.reserve("a", "-0.004")
        self.assertEqual(self.ledger.snapshot().reserved, D("0.00"))
        self.assertReconciled()

    def test_negative_actual_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1.00")
        self.assertEqual(self.ledger.step_state("a"), "reserved")
        self.assertReconciled()

    def test_blank_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("  ", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve(None, "1.00")  # type: ignore[arg-type]

    def test_amount_over_maximum_rejected(self) -> None:
        big = CostLedger("1000000000000.00")
        with self.assertRaises(LedgerError):
            big.reserve("a", "1000000000000.01")
        with self.assertRaises(LedgerError):
            CostLedger("1000000000000.01")


class TestInvalidTransitions(LedgerTestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")
        self.assertEqual(self.ledger.snapshot().reserved, D("5.00"))
        self.assertReconciled()

    def test_duplicate_reservation_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger.settle("a", "4.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")
        self.assertReconciled()

    def test_duplicate_reservation_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")
        self.assertReconciled()

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1.00")
        self.assertEqual(self.ledger.audit_log, ())
        self.assertReconciled()

    def test_double_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger.settle("a", "4.00")
        before = self.ledger.snapshot()
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1.00")
        self.assertEqual(self.ledger.snapshot(), before)
        self.assertReconciled()

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1.00")
        self.assertReconciled()

    def test_release_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")
        self.assertReconciled()

    def test_release_settled_step_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger.settle("a", "5.00")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.assertEqual(self.ledger.snapshot().settled, D("5.00"))
        self.assertReconciled()

    def test_double_release_rejected(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.assertReconciled()


class TestReleaseAndReconciliation(LedgerTestCase):
    def test_release_returns_full_hold(self) -> None:
        self.ledger.reserve("a", "30.00")
        snap = self.ledger.release("a")
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("100.00"))
        self.assertEqual(self.ledger.audit_log[-1].released, D("30.00"))
        self.assertReconciled()

    def test_mixed_workflow_reconciles_after_every_step(self) -> None:
        ledger = CostLedger("100.00")
        steps = [
            ("reserve", "below", "30.00"),
            ("reserve", "exact", "20.00"),
            ("reserve", "over", "20.00"),
            ("reserve", "open", "10.00"),
            ("reserve", "dropped", "5.00"),
            ("settle", "below", "12.34"),
            ("settle", "exact", "20.00"),
            ("settle", "over", "23.00"),
            ("release", "dropped", None),
        ]
        for action, step_id, amount in steps:
            if action == "reserve":
                ledger.reserve(step_id, amount)
            elif action == "settle":
                ledger.settle(step_id, amount)
            else:
                ledger.release(step_id)
            self.assertReconciled(ledger)
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("10.00"))  # "open" still on hold
        self.assertEqual(snap.settled, D("55.34"))
        self.assertEqual(snap.available, D("34.66"))
        report = ledger.reconcile()
        self.assertEqual(report.holds, D("85.00"))
        self.assertEqual(report.excess, D("3.00"))
        self.assertEqual(report.settled, D("55.34"))
        self.assertEqual(report.released, D("17.66") + D("5.00"))
        self.assertEqual(report.on_hold, D("10.00"))

    def test_reconcile_detects_imbalance(self) -> None:
        self.ledger.reserve("a", "5.00")
        self.ledger._steps["a"].state = "settled"  # corrupt on purpose
        self.assertFalse(self.ledger.reconcile().balanced)


class TestAuditLog(LedgerTestCase):
    def test_entries_ordered_and_deterministic(self) -> None:
        self.ledger.reserve("a", "10.00")
        self.ledger.reserve("b", "5.00")
        self.ledger.settle("a", "7.00")
        self.ledger.release("b")
        log = self.ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].released, D("3.00"))
        self.assertEqual(log[2].to_dict(), {
            "seq": 3, "action": "settle", "step_id": "a",
            "amount": "7.00", "released": "3.00", "excess": "0.00",
        })

    def test_refused_operations_not_logged(self) -> None:
        self.ledger.reserve("a", "10.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("b", "1000.00")
        self.assertEqual(len(self.ledger.audit_log), 1)

    def test_audit_log_is_immutable_view(self) -> None:
        self.ledger.reserve("a", "1.00")
        self.assertIsInstance(self.ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
