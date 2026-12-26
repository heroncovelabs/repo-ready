import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6b_005 import (
    CostLedger,
    DuplicateStepError,
    InvalidAmountError,
    LedgerError,
    OverBudgetError,
    UnknownStepError,
    to_cents,
)


def D(value: str) -> Decimal:
    return Decimal(value)


class CentRoundingTests(unittest.TestCase):
    def test_half_up_rounds_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("1.005"), D("1.01"))
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents("2.5049"), D("2.50"))

    def test_result_is_decimal_with_two_places(self) -> None:
        value = to_cents(3)
        self.assertIsInstance(value, Decimal)
        self.assertEqual(str(value), "3.00")

    def test_reserve_rounds_input_to_cents(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.333")
        self.assertEqual(ledger.snapshot().reserved, D("0.33"))

    def test_float_is_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(0.1)
        ledger = CostLedger("1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 0.1)

    def test_bool_and_non_finite_are_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(True)
        with self.assertRaises(InvalidAmountError):
            to_cents("NaN")
        with self.assertRaises(InvalidAmountError):
            to_cents("Infinity")
        with self.assertRaises(InvalidAmountError):
            to_cents("abc")

    def test_non_string_step_id_is_refused(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "0.10")
        with self.assertRaises(LedgerError):
            ledger.reserve(7, "0.10")  # type: ignore[arg-type]


class NegativeAmountTests(unittest.TestCase):
    def test_negative_cap_refused(self) -> None:
        with self.assertRaises(InvalidAmountError):
            CostLedger("-1.00")

    def test_negative_reservation_refused(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_charge_refused(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.50")
        self.assertEqual(ledger.step_status("a"), "reserved")


class OverBudgetTests(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, D("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_fills_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_excess_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available 1.00
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")  # excess 1.01 > available 1.00
        self.assertEqual(ledger.step_status("a"), "reserved")
        self.assertTrue(ledger.reconcile().balanced)

    def test_excess_exactly_covered_by_free_budget_accepted(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # available 1.00
        ledger.settle("a", "5.00")  # excess 1.00 == available 1.00
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        self.assertTrue(ledger.reconcile().balanced)


class DuplicateAndInvalidTransitionTests(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "0.10")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "0.10")
        self.assertEqual(ledger.audit_log, ())

    def test_settle_twice_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, D("1.00"))
        self.assertTrue(ledger.reconcile().balanced)

    def test_all_refusals_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(DuplicateStepError, LedgerError))
        self.assertTrue(issubclass(UnknownStepError, LedgerError))
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))


class PartialRefundTests(unittest.TestCase):
    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        entry = ledger.settle("a", "1.25")
        self.assertEqual(entry.released, D("1.75"))
        self.assertEqual(entry.excess, D("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("1.25"))
        self.assertEqual(snap.available, D("8.75"))

    def test_full_release_with_zero_charge(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().available, D("10.00"))
        self.assertEqual(ledger.reconcile().released, D("3.00"))


class ReconciliationTests(unittest.TestCase):
    def assertBalanced(self, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        self.assertTrue(rec.balanced, rec)
        self.assertEqual(rec.holds + rec.excess, rec.settled + rec.released + rec.on_hold)

    def test_reconciles_while_step_is_open(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.50")
        rec = ledger.reconcile()
        self.assertEqual(rec.on_hold, D("2.50"))
        self.assertBalanced(ledger)

    def test_reconciles_when_charged_below_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.50")
        ledger.settle("a", "1.00")
        rec = ledger.reconcile()
        self.assertEqual((rec.settled, rec.released, rec.excess), (D("1.00"), D("1.50"), D("0.00")))
        self.assertBalanced(ledger)

    def test_reconciles_when_charged_exactly_at_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.50")
        ledger.settle("a", "2.50")
        rec = ledger.reconcile()
        self.assertEqual((rec.settled, rec.released, rec.excess), (D("2.50"), D("0.00"), D("0.00")))
        self.assertBalanced(ledger)

    def test_reconciles_when_charged_above_hold_counts_excess(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.50")
        ledger.reserve("b", "1.00")
        ledger.settle("a", "3.00")
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, D("0.50"))
        self.assertEqual(rec.settled, D("3.00"))
        self.assertEqual(rec.holds, D("3.50"))
        self.assertBalanced(ledger)

    def test_reconciles_across_mixed_steps(self) -> None:
        ledger = CostLedger("20.00")
        ledger.reserve("a", "5.00")
        self.assertBalanced(ledger)
        ledger.reserve("b", "4.00")
        self.assertBalanced(ledger)
        ledger.settle("a", "6.00")  # above hold
        self.assertBalanced(ledger)
        ledger.settle("b", "1.10")  # below hold
        self.assertBalanced(ledger)
        ledger.reserve("c", "0.01")  # still open
        self.assertBalanced(ledger)
        ledger.settle("c", "0.01")  # exactly at hold
        self.assertBalanced(ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.on_hold, D("0.00"))
        self.assertEqual(rec.settled, D("7.11"))

    def test_refused_operations_do_not_break_balance(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")
        self.assertBalanced(ledger)
        ledger.settle("a", "5.00")
        self.assertBalanced(ledger)


class SnapshotAndAuditTests(unittest.TestCase):
    def test_snapshot_fields_and_deterministic_dict(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.50")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "1.50", "available": "8.50"},
        )
        self.assertEqual(ledger.snapshot(), ledger.snapshot())

    def test_audit_log_is_ordered_and_records_snapshots(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.reserve("b", "1.00")
        ledger.settle("a", "2.50")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("settle", "a")])
        self.assertEqual(log[-1].excess, D("0.50"))
        self.assertEqual(log[-1].snapshot.available, D("6.50"))
        self.assertEqual(log[0].snapshot.reserved, D("2.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2.00")
        with self.assertRaises(UnknownStepError):
            ledger.settle("a", "0.10")
        self.assertEqual(ledger.audit_log, ())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.10")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
