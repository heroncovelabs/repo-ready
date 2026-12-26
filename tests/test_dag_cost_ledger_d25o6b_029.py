import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_029 import (
    DagCostLedger,
    LedgerError,
    quantize_cents,
)

D = Decimal


class _LedgerCase(unittest.TestCase):
    def make(self, cap: str = "100.00") -> DagCostLedger:
        return DagCostLedger(D(cap))

    def assertReconciles(self, ledger: DagCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(
            report.total_holds + report.total_excess,
            report.settled + report.released + report.reserved,
        )


class TestSnapshotAndBasics(_LedgerCase):
    def test_initial_snapshot(self) -> None:
        snap = self.make("50").snapshot()
        self.assertEqual(snap.as_dict(), {
            "cap": "50.00", "reserved": "0.00", "settled": "0.00", "available": "50.00",
        })

    def test_snapshot_after_reserve_and_settle_is_deterministic(self) -> None:
        a = self.make()
        b = self.make()
        for ledger in (a, b):
            ledger.reserve("s1", "10.00")
            ledger.reserve("s2", "5.00")
            ledger.settle("s1", "7.00")
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.snapshot().as_dict(), {
            "cap": "100.00", "reserved": "5.00", "settled": "7.00", "available": "88.00",
        })

    def test_audit_log_is_ordered(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "1.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "0.50")
        ledger.settle("b", "3.00")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log], [
            ("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("settle", "b"),
        ])
        self.assertEqual(log[2].released, D("0.50"))
        self.assertEqual(log[3].excess, D("1.00"))

    def test_audit_log_is_not_mutated_by_refused_operation(self) -> None:
        ledger = self.make("10")
        ledger.reserve("a", "5")
        before = ledger.audit_log
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "6")
        self.assertEqual(ledger.audit_log, before)
        self.assertEqual(ledger.snapshot().available, D("5.00"))

    def test_non_decimal_cap_and_negative_cap_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DagCostLedger(10.0)  # type: ignore[arg-type]
        with self.assertRaises(LedgerError):
            DagCostLedger(D("-1"))


class TestExactCentRounding(_LedgerCase):
    def test_quantize_half_up(self) -> None:
        self.assertEqual(quantize_cents("x", "0.005"), D("0.01"))
        self.assertEqual(quantize_cents("x", "0.004"), D("0.00"))
        self.assertEqual(quantize_cents("x", "1.005"), D("1.01"))
        self.assertEqual(quantize_cents("x", "2.675"), D("2.68"))
        self.assertEqual(quantize_cents("x", "7"), D("7.00"))

    def test_rounded_hold_is_stored_in_cents(self) -> None:
        ledger = self.make()
        entry = ledger.reserve("a", "0.005")
        self.assertEqual(entry.amount, D("0.01"))
        self.assertEqual(ledger.snapshot().reserved, D("0.01"))

    def test_thirds_do_not_drift(self) -> None:
        ledger = self.make("0.10")
        ledger.reserve("a", "0.03")
        ledger.reserve("b", "0.03")
        ledger.reserve("c", "0.04")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertEqual(ledger.snapshot().reserved, D("0.10"))
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        self.assertReconciles(ledger)

    def test_rounded_actual_charge_is_cents(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "10.00")
        entry = ledger.settle("a", "3.335")
        self.assertEqual(entry.amount, D("3.34"))
        self.assertEqual(ledger.snapshot().settled, D("3.34"))
        self.assertEqual(ledger.snapshot().available, D("96.66"))
        self.assertReconciles(ledger)

    def test_float_inputs_rejected(self) -> None:
        ledger = self.make()
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)  # type: ignore[arg-type]
        ledger.reserve("b", "1.00")
        with self.assertRaises(TypeError):
            ledger.settle("b", 1.0)  # type: ignore[arg-type]
        self.assertEqual(ledger.snapshot().settled, D("0.00"))

    def test_non_finite_and_malformed_rejected(self) -> None:
        ledger = self.make()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)  # type: ignore[arg-type]


class TestPartialRefundOnSettlement(_LedgerCase):
    def test_charged_below_hold_releases_remainder(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "10.00")
        entry = ledger.settle("a", "6.25")
        self.assertEqual(entry.released, D("3.75"))
        self.assertEqual(entry.excess, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("6.25"))
        self.assertEqual(snap.available, D("93.75"))
        self.assertReconciles(ledger)

    def test_charged_exactly_at_hold_releases_nothing(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "10.00")
        entry = ledger.settle("a", "10.00")
        self.assertEqual(entry.released, D("0.00"))
        self.assertEqual(entry.excess, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (D("0.00"), D("10.00"), D("90.00")))
        self.assertReconciles(ledger)

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "10.00")
        entry = ledger.settle("a", "0")
        self.assertEqual(entry.released, D("10.00"))
        self.assertEqual(ledger.snapshot().available, D("100.00"))
        self.assertReconciles(ledger)

    def test_still_open_hold_is_reconciled(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "4.00")
        report = ledger.reconcile()
        self.assertEqual(report.reserved, D("14.00"))
        self.assertEqual(report.settled, D("0.00"))
        self.assertEqual(report.released, D("0.00"))
        self.assertReconciles(ledger)


class TestChargeAboveHold(_LedgerCase):
    def test_excess_accepted_when_free_budget_covers_it(self) -> None:
        ledger = self.make("100.00")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "10.00")
        entry = ledger.settle("a", "15.00")  # excess 5.00, free = 80.00
        self.assertEqual(entry.excess, D("5.00"))
        self.assertEqual(entry.released, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("10.00"))
        self.assertEqual(snap.settled, D("15.00"))
        self.assertEqual(snap.available, D("75.00"))
        self.assertReconciles(ledger)

    def test_excess_reconciles_before_and_after(self) -> None:
        ledger = self.make("100.00")
        ledger.reserve("a", "10.00")
        self.assertReconciles(ledger)
        ledger.settle("a", "12.50")
        report = ledger.reconcile()
        self.assertEqual(report.total_holds, D("10.00"))
        self.assertEqual(report.total_excess, D("2.50"))
        self.assertEqual(report.settled, D("12.50"))
        self.assertTrue(report.balanced)

    def test_excess_exactly_equal_to_free_budget_accepted(self) -> None:
        ledger = self.make("20.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "20.00")  # excess 10.00 == free budget
        snap = ledger.snapshot()
        self.assertEqual(snap.available, D("0.00"))
        self.assertEqual(snap.settled, D("20.00"))
        self.assertReconciles(ledger)

    def test_excess_one_cent_over_free_budget_refused(self) -> None:
        ledger = self.make("20.00")
        ledger.reserve("a", "10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "20.01")
        # Refusal leaves the hold open and the books unchanged.
        snap = ledger.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (D("10.00"), D("0.00"), D("10.00")))
        self.assertEqual(len(ledger.audit_log), 1)
        self.assertReconciles(ledger)
        # The step can still be settled within budget afterwards.
        ledger.settle("a", "20.00")
        self.assertReconciles(ledger)

    def test_excess_counts_against_other_open_holds(self) -> None:
        ledger = self.make("20.00")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "10.00")  # available now 5.00
        with self.assertRaises(LedgerError):
            ledger.settle("a", "11.00")  # excess 6.00 > free 5.00
        ledger.settle("a", "10.00")  # excess 5.00 fits
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)


class TestOverBudgetRefusal(_LedgerCase):
    def test_hold_above_available_refused(self) -> None:
        ledger = self.make("100.00")
        ledger.reserve("a", "60.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot().reserved, D("60.00"))
        self.assertReconciles(ledger)

    def test_hold_counts_settled_spend(self) -> None:
        ledger = self.make("100.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "90.00")  # settled 90, available 10
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "10.01")
        ledger.reserve("b", "10.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_exact_cap_allowed(self) -> None:
        ledger = self.make("30.00")
        ledger.reserve("a", "30.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertReconciles(ledger)

    def test_never_overcommits_across_many_steps(self) -> None:
        ledger = self.make("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        with self.assertRaises(LedgerError):
            ledger.reserve("s10", "0.01")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        self.assertReconciles(ledger)


class TestInvalidTransitions(_LedgerCase):
    def test_negative_hold_rejected(self) -> None:
        ledger = self.make()
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_actual_rejected(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.snapshot().reserved, D("5.00"))
        self.assertReconciles(ledger)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("5.00"))
        self.assertReconciles(ledger)

    def test_reserving_settled_step_again_rejected(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        self.assertReconciles(ledger)

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = self.make()
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_double_settlement_rejected(self) -> None:
        ledger = self.make()
        ledger.reserve("a", "5.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.00")
        snap = ledger.snapshot()
        self.assertEqual((snap.settled, snap.available), (D("2.00"), D("98.00")))
        self.assertReconciles(ledger)

    def test_invalid_step_ids_rejected(self) -> None:
        ledger = self.make()
        for bad in ("", None, 3):
            with self.assertRaises(LedgerError):
                ledger.reserve(bad, "1.00")  # type: ignore[arg-type]
            with self.assertRaises(LedgerError):
                ledger.settle(bad, "1.00")  # type: ignore[arg-type]
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
