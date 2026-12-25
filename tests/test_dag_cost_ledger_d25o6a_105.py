import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_105 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def ledger(cap: object = "100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger(cap)


class TestSnapshotsAndCap(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        snap = ledger("100").snapshot()
        self.assertEqual(snap, BalanceSnapshot(
            cap=Decimal("100.00"),
            reserved=Decimal("0.00"),
            settled=Decimal("0.00"),
            available=Decimal("100.00"),
        ))

    def test_cap_is_decimal_quantized_to_cents(self) -> None:
        self.assertEqual(ledger("10.005").workflow_cap_usd, Decimal("10.01"))
        self.assertEqual(ledger("10.004").workflow_cap_usd, Decimal("10.00"))

    def test_float_cap_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger("-1")

    def test_snapshot_after_reserve_and_settle(self) -> None:
        lg = ledger("50")
        lg.reserve("a", "20")
        snap = lg.snapshot()
        self.assertEqual(snap.reserved, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("30.00"))
        lg.settle("a", "12.50")
        snap = lg.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("12.50"))
        self.assertEqual(snap.available, Decimal("37.50"))

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> BalanceSnapshot:
            lg = ledger("30")
            lg.reserve("a", "10")
            lg.reserve("b", "5")
            lg.settle("a", "7")
            return lg.snapshot()

        self.assertEqual(run(), run())


class TestExactCentRounding(unittest.TestCase):
    def test_hold_rounds_half_up_to_cent(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "0.125")
        self.assertEqual(lg.snapshot().reserved, Decimal("0.13"))

    def test_hold_rounding_below_half_goes_down(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "0.124")
        self.assertEqual(lg.snapshot().reserved, Decimal("0.12"))

    def test_actual_rounds_half_up_and_release_is_exact(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "1.00")
        lg.settle("a", "0.335")  # -> 0.34 charged, 0.66 released
        snap = lg.snapshot()
        self.assertEqual(snap.settled, Decimal("0.34"))
        self.assertEqual(snap.available, Decimal("99.66"))
        self.assertEqual(lg.reconcile().released, Decimal("0.66"))
        self.assertTrue(lg.reconcile().balanced)

    def test_repeating_decimals_never_leak_sub_cent_amounts(self) -> None:
        lg = ledger("10")
        for i in range(3):
            lg.reserve(f"s{i}", "3.333")
        self.assertEqual(lg.snapshot().reserved, Decimal("9.99"))
        for i in range(3):
            lg.settle(f"s{i}", "1.115")
        snap = lg.snapshot()
        self.assertEqual(snap.settled, Decimal("3.36"))  # 3 x 1.12
        self.assertEqual(snap.available, Decimal("6.64"))
        self.assertTrue(lg.reconcile().balanced)

    def test_float_hold_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ledger().reserve("a", 1.5)

    def test_float_actual_rejected(self) -> None:
        lg = ledger()
        lg.reserve("a", "5")
        with self.assertRaises(TypeError):
            lg.settle("a", 1.0)
        self.assertTrue(lg.reconcile().balanced)

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "NaN")
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "Infinity")


class TestPartialRefundOnSettlement(unittest.TestCase):
    def test_charge_below_hold_releases_remainder(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        self.assertTrue(lg.reconcile().balanced)  # open hold
        lg.settle("a", "15")
        self.assertTrue(lg.reconcile().balanced)
        rec = lg.reconcile()
        self.assertEqual(rec.settled, Decimal("15.00"))
        self.assertEqual(rec.released, Decimal("25.00"))
        self.assertEqual(rec.on_hold, Decimal("0.00"))
        self.assertEqual(lg.snapshot().available, Decimal("85.00"))

    def test_zero_charge_refunds_full_hold(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.settle("a", "0")
        self.assertEqual(lg.reconcile().released, Decimal("40.00"))
        self.assertEqual(lg.snapshot().available, Decimal("100.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_release_refunds_open_hold(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "30")
        lg.release("a")
        self.assertEqual(lg.snapshot().available, Decimal("100.00"))
        self.assertEqual(lg.reconcile().released, Decimal("30.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_open_hold_reconciles_before_settlement(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        lg.reserve("b", "20")
        rec = lg.reconcile()
        self.assertEqual(rec.on_hold, Decimal("30.00"))
        self.assertEqual(rec.settled, Decimal("0.00"))
        self.assertTrue(rec.balanced)


class TestChargeAtOrAboveHold(unittest.TestCase):
    def test_charge_exactly_at_hold(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "25")
        lg.settle("a", "25")
        rec = lg.reconcile()
        self.assertEqual(rec.released, Decimal("0.00"))
        self.assertEqual(rec.excess, Decimal("0.00"))
        self.assertEqual(rec.settled, Decimal("25.00"))
        self.assertTrue(rec.balanced)

    def test_excess_accepted_when_free_budget_covers_it(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.settle("a", "55")  # excess 15 fits in free 60
        snap = lg.snapshot()
        self.assertEqual(snap.settled, Decimal("55.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("45.00"))
        rec = lg.reconcile()
        self.assertEqual(rec.excess, Decimal("15.00"))
        self.assertEqual(rec.released, Decimal("0.00"))
        self.assertTrue(rec.balanced)

    def test_excess_reconciles_with_other_open_holds(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.reserve("b", "30")
        lg.settle("a", "50")  # excess 10, free = 100-70 = 30
        rec = lg.reconcile()
        self.assertEqual(rec.holds, Decimal("70.00"))
        self.assertEqual(rec.excess, Decimal("10.00"))
        self.assertEqual(rec.settled, Decimal("50.00"))
        self.assertEqual(rec.on_hold, Decimal("30.00"))
        self.assertTrue(rec.balanced)
        self.assertEqual(lg.snapshot().available, Decimal("20.00"))

    def test_excess_may_consume_entire_free_budget(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.settle("a", "100")  # excess 60 == free 60
        self.assertEqual(lg.snapshot().available, Decimal("0.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_excess_beyond_free_budget_refused_and_state_unchanged(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.reserve("b", "20")
        before = lg.snapshot()
        # free = 40 (holds a=40, b=20); excess would be 41
        with self.assertRaises(LedgerError):
            lg.settle("a", "81")
        self.assertEqual(lg.snapshot(), before)
        self.assertTrue(lg.reconcile().balanced)
        self.assertEqual(len(lg.audit_log()), 2)
        # step is still open and can still be settled within budget
        lg.settle("a", "80")
        self.assertTrue(lg.reconcile().balanced)

    def test_excess_at_exact_free_budget_boundary_plus_cent_refused(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        with self.assertRaises(LedgerError):
            lg.settle("a", "100.01")
        self.assertTrue(lg.reconcile().balanced)
        lg.settle("a", "100.00")
        self.assertTrue(lg.reconcile().balanced)


class TestOverBudgetRefusal(unittest.TestCase):
    def test_hold_exceeding_cap_refused(self) -> None:
        lg = ledger("50")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "50.01")
        self.assertEqual(lg.audit_log(), ())
        self.assertTrue(lg.reconcile().balanced)

    def test_hold_exceeding_remaining_after_holds_refused(self) -> None:
        lg = ledger("50")
        lg.reserve("a", "30")
        with self.assertRaises(LedgerError):
            lg.reserve("b", "20.01")
        self.assertEqual(lg.snapshot().reserved, Decimal("30.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_hold_fitting_exactly_accepted(self) -> None:
        lg = ledger("50")
        lg.reserve("a", "30")
        lg.reserve("b", "20")
        self.assertEqual(lg.snapshot().available, Decimal("0.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_hold_refused_when_settled_spend_consumes_budget(self) -> None:
        lg = ledger("50")
        lg.reserve("a", "30")
        lg.settle("a", "30")
        with self.assertRaises(LedgerError):
            lg.reserve("b", "20.01")
        lg.reserve("b", "20")
        self.assertTrue(lg.reconcile().balanced)

    def test_refused_hold_leaves_no_trace(self) -> None:
        lg = ledger("10")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "11")
        # the same step id can still be reserved within budget afterwards
        lg.reserve("a", "10")
        self.assertEqual([e.step_id for e in lg.audit_log()], ["a"])


class TestInvalidInputsAndTransitions(unittest.TestCase):
    def test_negative_hold_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "-0.01")

    def test_negative_actual_rejected(self) -> None:
        lg = ledger()
        lg.reserve("a", "5")
        with self.assertRaises(LedgerError):
            lg.settle("a", "-1")
        self.assertTrue(lg.reconcile().balanced)

    def test_invalid_decimal_string_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "twelve")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("  ", "1")

    def test_duplicate_reservation_rejected(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "5")
        self.assertEqual(lg.snapshot().reserved, Decimal("10.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_reservation_after_settlement_is_duplicate(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        lg.settle("a", "10")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "1")
        self.assertTrue(lg.reconcile().balanced)

    def test_reservation_after_release_is_duplicate(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        lg.release("a")
        with self.assertRaises(LedgerError):
            lg.reserve("a", "1")
        self.assertTrue(lg.reconcile().balanced)

    def test_settling_unreserved_step_rejected(self) -> None:
        lg = ledger("100")
        with self.assertRaises(LedgerError):
            lg.settle("ghost", "1")
        self.assertEqual(lg.audit_log(), ())

    def test_double_settlement_rejected(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        lg.settle("a", "4")
        with self.assertRaises(LedgerError):
            lg.settle("a", "4")
        self.assertEqual(lg.snapshot().settled, Decimal("4.00"))
        self.assertTrue(lg.reconcile().balanced)

    def test_release_after_settlement_rejected(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        lg.settle("a", "4")
        with self.assertRaises(LedgerError):
            lg.release("a")
        self.assertTrue(lg.reconcile().balanced)

    def test_release_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().release("ghost")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_sequenced(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.reserve("b", "20")
        lg.settle("a", "55")
        lg.release("b")
        log = lg.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.event for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])

    def test_settle_entry_records_release_and_excess(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.settle("a", "55")
        entry = lg.audit_log()[-1]
        self.assertEqual(entry, AuditEntry(
            seq=2,
            event="settle",
            step_id="a",
            amount=Decimal("55.00"),
            released=Decimal("0.00"),
            excess=Decimal("15.00"),
        ))

    def test_settle_below_hold_entry_records_release(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "40")
        lg.settle("a", "15")
        entry = lg.audit_log()[-1]
        self.assertEqual(entry.released, Decimal("25.00"))
        self.assertEqual(entry.excess, Decimal("0.00"))

    def test_audit_log_is_read_only_copy(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "1")
        log = lg.audit_log()
        self.assertIsInstance(log, tuple)
        lg.reserve("b", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(lg.audit_log()), 2)


class TestReconciliationAcrossSteps(unittest.TestCase):
    def test_reconciles_after_every_kind_of_step(self) -> None:
        lg = ledger("200")
        steps = [
            ("reserve", "below", "50"),
            ("reserve", "exact", "30"),
            ("reserve", "above", "20"),
            ("reserve", "released", "10"),
            ("reserve", "open", "15"),
            ("settle", "below", "20"),
            ("settle", "exact", "30"),
            ("settle", "above", "27.50"),
            ("release", "released", None),
        ]
        for op, step, value in steps:
            if op == "reserve":
                lg.reserve(step, value)
            elif op == "settle":
                lg.settle(step, value)
            else:
                lg.release(step)
            self.assertTrue(lg.reconcile().balanced, f"unbalanced after {op} {step}")
        rec = lg.reconcile()
        self.assertEqual(rec.holds, Decimal("125.00"))
        self.assertEqual(rec.excess, Decimal("7.50"))
        self.assertEqual(rec.settled, Decimal("77.50"))
        self.assertEqual(rec.released, Decimal("40.00"))
        self.assertEqual(rec.on_hold, Decimal("15.00"))
        self.assertEqual(lg.snapshot().available, Decimal("107.50"))

    def test_reconciliation_identity_fields(self) -> None:
        lg = ledger("100")
        lg.reserve("a", "10")
        rec = lg.reconcile()
        self.assertEqual(rec.left, rec.right)
        self.assertEqual(rec.left, Decimal("10.00"))


if __name__ == "__main__":
    unittest.main()
