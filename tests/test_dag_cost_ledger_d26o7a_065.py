import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_065 import (
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
)

D = Decimal


def make(cap="100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger("wf-1", cap)


class CentRoundingTests(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = make("10")
        self.assertEqual(ledger.cap, D("10.00"))
        ledger.reserve("a", "1.005")  # half rounds up
        ledger.reserve("b", "1.004")  # rounds down
        ledger.reserve("c", D("0.1") + D("0.2"))  # exact decimal, no float drift
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("2.31"))
        self.assertEqual(snap.available, D("7.69"))

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = make("10")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.995")  # rounds up to 2.00 -> no refund
        self.assertEqual(ledger.released_total, D("0.00"))
        self.assertEqual(ledger.settled_total, D("2.00"))

    def test_float_and_bool_rejected(self) -> None:
        ledger = make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", True)
        with self.assertRaises(InvalidAmountError):
            make(1.5)

    def test_non_finite_and_malformed_rejected(self) -> None:
        ledger = make()
        for bad in ("NaN", "Infinity", "abc", ""):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))


class NegativeAmountTests(unittest.TestCase):
    def test_negative_hold_rejected(self) -> None:
        ledger = make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_actual_rejected(self) -> None:
        ledger = make()
        ledger.reserve("a", "5.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-1.00")
        self.assertEqual(ledger.step_state("a"), "reserved")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            make("-1")


class OverBudgetTests(unittest.TestCase):
    def test_hold_beyond_cap_refused(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.step_state("b"), None)
        self.assertEqual(ledger.snapshot().available, D("4.00"))

    def test_hold_exactly_filling_cap_accepted(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.available, D("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "6.01")
        ledger.reserve("b", "6.00")

    def test_charge_above_hold_accepted_when_free_budget_covers_it(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "5.00")  # excess 1.00, free budget is 6.00
        self.assertEqual(ledger.excess_total, D("1.00"))
        self.assertEqual(ledger.snapshot().available, D("5.00"))

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")  # free now 1.00
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
        # Refused settle leaves the step open and balances untouched.
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(ledger.excess_total, D("0.00"))
        self.assertEqual(ledger.snapshot().available, D("1.00"))
        ledger.settle("a", "5.00")  # exactly the free budget is fine
        self.assertEqual(ledger.available, D("0.00"))


class SettlementRefundTests(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "3.00")
        snap = ledger.settle("a", "1.25")
        self.assertEqual(ledger.released_total, D("1.75"))
        self.assertEqual(ledger.settled_total, D("1.25"))
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.available, D("8.75"))

    def test_zero_actual_refunds_full_hold(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.released_total, D("3.00"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))


class InvalidTransitionTests(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = make()
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        self.assertEqual(ledger.snapshot().reserved, D("1.00"))

    def test_duplicate_reservation_refused_after_settlement(self) -> None:
        ledger = make()
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "0.50")

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = make()
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1.00")

    def test_double_settlement_refused(self) -> None:
        ledger = make()
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.settled_total, D("1.00"))

    def test_blank_step_id_rejected(self) -> None:
        ledger = make()
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("  ", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle(None, "1.00")


class SnapshotAndAuditTests(unittest.TestCase):
    def test_snapshot_fields_and_dict_are_deterministic(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "2.50")
        snap = ledger.snapshot()
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "2.50", "settled": "0.00", "available": "7.50"},
        )
        self.assertEqual(snap, ledger.snapshot())

    def test_audit_log_is_ordered_and_records_only_successes(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1.00")
        ledger.reserve("b", "3.00")
        ledger.settle("b", "4.00")
        ledger.settle("a", "1.00")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.action, e.step_id) for e in log],
                         [("reserve", "a"), ("reserve", "b"), ("settle", "b"), ("settle", "a")])
        self.assertEqual(log[2].excess, D("1.00"))
        self.assertEqual(log[3].released, D("1.00"))


class ReconciliationTests(unittest.TestCase):
    def assertBalanced(self, ledger: WorkflowCostLedger) -> None:
        report = ledger.reconcile()
        self.assertTrue(report.balanced, report)
        self.assertEqual(report.difference, D("0.00"))

    def test_open_holds_reconcile(self) -> None:
        ledger = make("10.00")
        ledger.reserve("open", "3.00")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().reserved, D("3.00"))

    def test_charged_below_hold_reconciles(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.10")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().released, D("1.90"))

    def test_charged_exactly_at_hold_reconciles(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.00")
        self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().released, D("0.00"))

    def test_charged_above_hold_reconciles_with_excess(self) -> None:
        ledger = make("10.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "3.75")
        self.assertBalanced(ledger)
        report = ledger.reconcile()
        self.assertEqual(report.excess_total, D("0.75"))
        self.assertEqual(report.holds_total + report.excess_total, D("3.75"))

    def test_mixed_steps_reconcile_after_every_step(self) -> None:
        ledger = make("20.00")
        steps = [
            ("reserve", "a", "5.00"),
            ("reserve", "b", "4.00"),
            ("settle", "a", "4.99"),   # below
            ("reserve", "c", "6.00"),
            ("settle", "b", "4.00"),   # exactly at
            ("settle", "c", "7.00"),   # above, free budget covers 1.00
            ("reserve", "d", "2.00"),  # still open
        ]
        for action, step, amount in steps:
            with self.subTest(action=action, step=step):
                getattr(ledger, action)(step, amount)
                self.assertBalanced(ledger)
        self.assertEqual(ledger.reconcile().excess_total, D("1.00"))
        self.assertEqual(ledger.reconcile().reserved, D("2.00"))

    def test_refused_operations_keep_ledger_balanced(self) -> None:
        ledger = make("5.00")
        ledger.reserve("a", "4.00")
        for call in (
            lambda: ledger.reserve("b", "2.00"),
            lambda: ledger.settle("a", "9.00"),
            lambda: ledger.settle("zz", "1.00"),
        ):
            with self.assertRaises(Exception):
                call()
            self.assertBalanced(ledger)


if __name__ == "__main__":
    unittest.main()
