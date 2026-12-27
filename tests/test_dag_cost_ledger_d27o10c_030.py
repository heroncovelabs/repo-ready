import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_030 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)

D = Decimal


def ledger(cap: str = "100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger(cap)


class ExactRoundingTests(unittest.TestCase):
    def test_half_cent_rounds_up_to_cent(self) -> None:
        self.assertEqual(ledger().reserve("a", "0.005").reserved, D("0.01"))

    def test_sub_half_cent_rounds_down_to_zero(self) -> None:
        self.assertEqual(ledger().reserve("a", "0.004").reserved, D("0.00"))

    def test_three_decimals_round_half_up(self) -> None:
        self.assertEqual(ledger().reserve("a", "1.235").reserved, D("1.24"))

    def test_decimal_arithmetic_is_exact_no_float_drift(self) -> None:
        lg = ledger("0.30")
        lg.reserve("a", "0.10")
        lg.reserve("b", "0.20")
        self.assertEqual(lg.snapshot().available, D("0.00"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", 0.1)

    def test_non_finite_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "NaN")


class NegativeSignTests(unittest.TestCase):
    """Sign is checked on the raw value, before rounding (-0.004 must not pass as -0.00)."""

    def test_negative_cap_minus_0_004_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-0.004")

    def test_negative_cap_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")

    def test_negative_hold_minus_0_004_is_refused(self) -> None:
        lg = ledger()
        with self.assertRaises(LedgerError):
            lg.reserve("a", "-0.004")
        self.assertEqual(lg.audit_log(), ())

    def test_negative_hold_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "-5")

    def test_negative_charge_minus_0_004_is_refused(self) -> None:
        lg = ledger()
        lg.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            lg.settle("a", "-0.004")
        self.assertEqual(lg.snapshot().reserved, D("1.00"))

    def test_negative_charge_is_refused(self) -> None:
        lg = ledger()
        lg.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            lg.settle("a", "-2")

    def test_zero_cap_and_zero_hold_are_allowed(self) -> None:
        lg = WorkflowCostLedger("0")
        lg.reserve("a", "0")
        self.assertEqual(lg.snapshot().available, D("0.00"))


class SnapshotAndLogTests(unittest.TestCase):
    def test_snapshot_fields_after_reserve(self) -> None:
        lg = ledger("10")
        snap = lg.reserve("a", "3.00")
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("3.00"), D("0.00"), D("7.00")))

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> tuple[BalanceSnapshot, tuple]:
            lg = ledger("10")
            lg.reserve("a", "3")
            lg.settle("a", "2")
            return lg.snapshot(), lg.audit_log()

        self.assertEqual(run(), run())

    def test_audit_log_is_ordered_with_sequence_numbers(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "3")
        lg.reserve("b", "2")
        lg.settle("a", "1")
        lg.release("b")
        log = lg.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", D("3.00")),
                ("reserve", "b", D("2.00")),
                ("settle", "a", D("1.00")),
                ("release", "a", D("2.00")),
                ("release", "b", D("2.00")),
            ],
        )

    def test_audit_log_has_no_entries_for_refused_operations(self) -> None:
        lg = ledger("1")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "2")
        self.assertEqual(lg.audit_log(), ())


class OverBudgetTests(unittest.TestCase):
    def test_reserve_over_cap_is_refused(self) -> None:
        lg = ledger("5")
        lg.reserve("a", "4")
        with self.assertRaises(LedgerError):
            lg.reserve("b", "1.01")
        self.assertEqual(lg.snapshot().reserved, D("4.00"))

    def test_reserve_exactly_cap_is_allowed(self) -> None:
        lg = ledger("5")
        lg.reserve("a", "4")
        lg.reserve("b", "1")
        self.assertEqual(lg.snapshot().available, D("0.00"))

    def test_overage_beyond_free_budget_is_refused(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "4")
        lg.reserve("b", "5")  # free budget is 1.00
        with self.assertRaises(LedgerError):
            lg.settle("a", "5.01")  # excess 1.01 > free 1.00
        self.assertEqual(lg.snapshot().settled, D("0.00"))
        self.assertIn("a", [e.step_id for e in lg.audit_log() if e.action == "reserve"])

    def test_overage_within_free_budget_is_accepted(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "4")
        lg.reserve("b", "5")
        snap = lg.settle("a", "5.00")  # excess 1.00 == free 1.00
        self.assertEqual(snap.settled, D("5.00"))
        self.assertEqual(snap.available, D("0.00"))

    def test_refused_settle_leaves_hold_open(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "4")
        with self.assertRaises(LedgerError):
            lg.settle("a", "11")
        self.assertEqual(lg.snapshot().reserved, D("4.00"))
        lg.settle("a", "4")  # still settleable afterwards


class ReconciliationTests(unittest.TestCase):
    def test_reconcile_empty_ledger(self) -> None:
        self.assertTrue(ledger().reconcile().balanced)

    def test_reconcile_with_open_hold(self) -> None:
        lg = ledger()
        lg.reserve("a", "3")
        r = lg.reconcile()
        self.assertEqual((r.holds, r.still_on_hold, r.settled, r.released), (D("3"), D("3"), D("0"), D("0")))

    def test_reconcile_charged_below_hold(self) -> None:
        lg = ledger()
        lg.reserve("a", "5")
        lg.settle("a", "2")
        r = lg.reconcile()
        self.assertEqual((r.holds, r.excess, r.settled, r.released, r.still_on_hold),
                         (D("5"), D("0"), D("2"), D("3"), D("0")))

    def test_reconcile_charged_exactly_at_hold(self) -> None:
        lg = ledger()
        lg.reserve("a", "5")
        lg.settle("a", "5")
        r = lg.reconcile()
        self.assertEqual((r.holds, r.excess, r.settled, r.released, r.still_on_hold),
                         (D("5"), D("0"), D("5"), D("0"), D("0")))

    def test_reconcile_charged_above_hold_counts_excess(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "5")
        lg.reserve("b", "1")
        lg.settle("a", "6")
        r = lg.reconcile()
        self.assertEqual((r.holds, r.excess, r.settled, r.released, r.still_on_hold),
                         (D("6"), D("1"), D("6"), D("0"), D("1")))
        self.assertTrue(r.balanced)

    def test_reconcile_released_step(self) -> None:
        lg = ledger()
        lg.reserve("a", "4")
        lg.release("a")
        r = lg.reconcile()
        self.assertEqual((r.holds, r.settled, r.released, r.still_on_hold),
                         (D("4"), D("0"), D("4"), D("0")))

    def test_reconcile_still_open_step_mixed_with_settled(self) -> None:
        lg = ledger("20")
        lg.reserve("a", "5")
        lg.reserve("b", "5")
        lg.reserve("c", "5")
        lg.settle("a", "3")
        lg.settle("b", "7")
        r = lg.reconcile()
        self.assertEqual((r.holds, r.excess, r.settled, r.released, r.still_on_hold),
                         (D("15"), D("2"), D("10"), D("2"), D("5")))
        self.assertTrue(r.balanced)

    def test_reconcile_after_every_step_kind(self) -> None:
        lg = ledger("10")
        steps = [
            lambda: lg.reserve("below", "3"),
            lambda: lg.reserve("exact", "2"),
            lambda: lg.reserve("above", "2"),
            lambda: lg.reserve("rel", "1"),
            lambda: lg.reserve("open", "1"),
            lambda: lg.settle("below", "1"),
            lambda: lg.settle("exact", "2"),
            lambda: lg.settle("above", "2.50"),
            lambda: lg.release("rel"),
        ]
        for step in steps:
            step()
            self.assertTrue(lg.reconcile().balanced)
        self.assertTrue(lg.reconcile().balanced)


class InvalidTransitionTests(unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        lg = ledger()
        lg.reserve("a", "1")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "1")

    def test_duplicate_reservation_after_settlement_is_refused(self) -> None:
        lg = ledger()
        lg.reserve("a", "1")
        lg.settle("a", "1")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "1")

    def test_settling_unreserved_step_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().settle("ghost", "1")

    def test_settling_twice_is_refused(self) -> None:
        lg = ledger()
        lg.reserve("a", "2")
        lg.settle("a", "1")
        with self.assertRaises(LedgerError):
            lg.settle("a", "1")

    def test_releasing_unreserved_step_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().release("ghost")

    def test_releasing_settled_step_is_refused(self) -> None:
        lg = ledger()
        lg.reserve("a", "2")
        lg.settle("a", "2")
        with self.assertRaises(LedgerError):
            lg.release("a")

    def test_empty_step_id_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("  ", "1")


class PartialRefundTests(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "5.00")
        snap = lg.settle("a", "3.25")
        self.assertEqual(snap, BalanceSnapshot(D("10.00"), D("0.00"), D("3.25"), D("6.75")))
        released = [e.amount for e in lg.audit_log() if e.action == "release"]
        self.assertEqual(released, [D("1.75")])

    def test_settle_at_zero_refunds_full_hold(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "5")
        snap = lg.settle("a", "0")
        self.assertEqual(snap.available, D("10.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_refund_respects_cent_rounding(self) -> None:
        lg = ledger("10")
        lg.reserve("a", "1.004")  # holds 1.00
        lg.settle("a", "0.996")  # charge rounds to 1.00, no refund
        self.assertEqual(lg.snapshot().settled, D("1.00"))
        self.assertEqual([e.action for e in lg.audit_log()], ["reserve", "settle"])


if __name__ == "__main__":
    unittest.main()
