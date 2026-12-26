import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_080 import (
    BudgetExceededError,
    CostLedger,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    ReconciliationError,
    to_cents,
)

D = Decimal


class RoundingTests(unittest.TestCase):
    def test_half_up_rounds_to_cent(self) -> None:
        self.assertEqual(to_cents("0.005"), D("0.01"))
        self.assertEqual(to_cents("10.125"), D("10.13"))

    def test_below_half_cent_rounds_down(self) -> None:
        self.assertEqual(to_cents("0.004"), D("0.00"))
        self.assertEqual(to_cents("1.004"), D("1.00"))

    def test_exact_cents_are_kept_and_sum_exactly(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "0.1")
        ledger.reserve("b", "0.2")
        self.assertEqual(ledger.snapshot().reserved, D("0.30"))
        self.assertEqual(str(ledger.snapshot().available), "0.70")

    def test_float_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(0.1)

    def test_bool_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(True)

    def test_non_numeric_string_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents("abc")

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(D("NaN"))

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            CostLedger("-1")

    def test_negative_tiny_amount_rejected_before_rounding(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents("-0.001")


class ReconciliationHelper:
    """Checks the identity after every step in a scenario."""

    @staticmethod
    def check(test: unittest.TestCase, ledger: CostLedger) -> None:
        rec = ledger.reconcile()
        test.assertTrue(rec.balanced)
        test.assertEqual(rec.holds + rec.excess, rec.settled + rec.released + rec.on_hold)


class SettlementTests(unittest.TestCase):
    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("s1", "4.00")
        ReconciliationHelper.check(self, ledger)
        snap = ledger.settle("s1", "2.50")
        self.assertEqual(snap.settled, D("2.50"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("7.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.released, D("1.50"))
        self.assertEqual(rec.excess, D("0.00"))
        ReconciliationHelper.check(self, ledger)

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "3")
        ledger.settle("s1", "3")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("3.00"))
        self.assertEqual(snap.available, D("7.00"))
        self.assertEqual(ledger.reconcile().released, D("0.00"))
        ReconciliationHelper.check(self, ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "3")
        ledger.reserve("s2", "2")
        ReconciliationHelper.check(self, ledger)
        # free budget = 10 - 5 = 5, excess = 1.50 -> accepted
        snap = ledger.settle("s1", "4.50")
        self.assertEqual(snap.settled, D("4.50"))
        self.assertEqual(snap.reserved, D("2.00"))
        self.assertEqual(snap.available, D("3.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess, D("1.50"))
        self.assertEqual(rec.holds, D("5.00"))
        self.assertEqual(rec.settled, D("4.50"))
        self.assertEqual(rec.on_hold, D("2.00"))
        ReconciliationHelper.check(self, ledger)
        ledger.settle("s2", "1.00")
        ReconciliationHelper.check(self, ledger)
        self.assertEqual(ledger.reconcile().released, D("1.00"))

    def test_charge_above_hold_exactly_consuming_free_budget(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "3")
        ledger.reserve("s2", "2")
        ledger.settle("s1", "8")  # excess 5 == free budget 5
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        ReconciliationHelper.check(self, ledger)

    def test_release_cancels_whole_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "6")
        ledger.reserve("s2", "1")
        ReconciliationHelper.check(self, ledger)
        snap = ledger.release("s1")
        self.assertEqual(snap.reserved, D("1.00"))
        self.assertEqual(snap.available, D("9.00"))
        self.assertEqual(ledger.reconcile().released, D("6.00"))
        ledger.settle("s2", "1")
        ReconciliationHelper.check(self, ledger)
        self.assertEqual(ledger.step_status("s1"), "released")

    def test_still_open_hold_is_reconciled(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "2.25")
        rec = ledger.reconcile()
        self.assertEqual(rec.on_hold, D("2.25"))
        self.assertEqual(rec.settled, D("0.00"))
        ReconciliationHelper.check(self, ledger)


class BudgetTests(unittest.TestCase):
    def test_reservation_over_cap_refused(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s1", "4")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("s2", "1.01")
        self.assertIsNone(ledger.step_status("s2"))
        ReconciliationHelper.check(self, ledger)

    def test_reservation_counts_settled_spend(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s1", "1")
        ledger.settle("s1", "4")  # spent 4 of 5; available 1.00
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("s2", "1.01")
        ledger.reserve("s2", "1.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        ReconciliationHelper.check(self, ledger)

    def test_charge_above_hold_beyond_free_budget_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "3")
        ledger.reserve("s2", "3")
        ledger.reserve("s3", "3")
        # free = 1.00; excess = 1.01 -> refused
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.settle("s1", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.step_status("s1"), "reserved")
        ReconciliationHelper.check(self, ledger)
        # exactly the free budget is still accepted
        ledger.settle("s1", "4.00")
        ReconciliationHelper.check(self, ledger)

    def test_exact_cap_reservation_allowed(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s1", "5")
        self.assertEqual(ledger.snapshot().available, D("0.00"))
        ReconciliationHelper.check(self, ledger)


class TransitionTests(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("s1", "1")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))
        ReconciliationHelper.check(self, ledger)

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "1")
        ledger.settle("s1", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("s1", "1")
        ReconciliationHelper.check(self, ledger)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        ReconciliationHelper.check(self, ledger)

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "2")
        ledger.settle("s1", "1")
        before = ledger.snapshot()
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("s1", "1")
        self.assertEqual(ledger.snapshot(), before)
        ReconciliationHelper.check(self, ledger)

    def test_settle_after_release_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "2")
        ledger.release("s1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("s1", "1")
        ReconciliationHelper.check(self, ledger)

    def test_release_unreserved_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_negative_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("s1", "-1")
        self.assertIsNone(ledger.step_status("s1"))

    def test_negative_charge_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "1")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("s1", "-0.01")
        self.assertEqual(ledger.step_status("s1"), "reserved")
        ReconciliationHelper.check(self, ledger)

    def test_blank_step_id_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("  ", "1")

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))
        self.assertTrue(issubclass(ReconciliationError, LedgerError))


class SnapshotAndAuditTests(unittest.TestCase):
    def test_snapshot_as_dict_is_deterministic_strings(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "2.5")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )

    def test_audit_log_is_ordered_and_records_each_success(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s1", "3")
        ledger.reserve("s2", "2")
        ledger.settle("s1", "4")
        ledger.release("s2")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("s2", "1")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, str(e.amount)) for e in log],
            [
                ("open", "", "0.00"),
                ("reserve", "s1", "3.00"),
                ("reserve", "s2", "2.00"),
                ("settle", "s1", "4.00"),
                ("release", "s2", "2.00"),
            ],
        )
        self.assertEqual(log[-1].snapshot.available, D("6.00"))
        self.assertEqual(log[-1].snapshot.settled, D("4.00"))

    def test_identical_sequences_give_identical_logs(self) -> None:
        def run() -> list:
            ledger = CostLedger("10")
            ledger.reserve("a", "1.005")
            ledger.settle("a", "2")
            return [(e.seq, e.action, e.snapshot.as_dict()) for e in ledger.audit_log()]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
