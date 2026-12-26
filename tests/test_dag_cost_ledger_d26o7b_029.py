import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_029 import (
    DuplicateStepError,
    InvalidAmountError,
    LedgerError,
    OverBudgetError,
    OverHoldError,
    UnreservedStepError,
    WorkflowCostLedger,
    to_cents,
)

D = Decimal


class TestBalancesAndDecimal(unittest.TestCase):
    def test_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "30.00")
        ledger.reserve("b", "20.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, D("100.00"))
        self.assertEqual(snap.reserved, D("50.00"))
        self.assertEqual(snap.settled, D("0.00"))
        self.assertEqual(snap.available, D("50.00"))

    def test_settle_moves_hold_into_settled(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "30.00")
        ledger.settle("a", "12.50")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, D("0.00"))
        self.assertEqual(snap.settled, D("12.50"))
        self.assertEqual(snap.available, D("87.50"))

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger(100.0)
        ledger = WorkflowCostLedger("100.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", 1.5)
        self.assertEqual(ledger.snapshot().reserved, D("0.00"))

    def test_string_literals_parse_exactly(self) -> None:
        self.assertEqual(to_cents("0.1") + to_cents("0.2"), D("0.30"))
        self.assertEqual(to_cents("1e2"), D("100.00"))

    def test_bool_malformed_and_non_finite_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "", True, D("NaN"), D("Infinity"), None):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidAmountError):
                    ledger.reserve("x", bad)


class TestExactCentRounding(unittest.TestCase):
    def test_half_up_rounding_to_cents(self) -> None:
        self.assertEqual(to_cents(D("0.005")), D("0.01"))
        self.assertEqual(to_cents(D("0.004")), D("0.00"))
        self.assertEqual(to_cents(D("1.005")), D("1.01"))
        self.assertEqual(to_cents(D("2.675")), D("2.68"))
        self.assertEqual(to_cents(3), D("3.00"))

    def test_rounding_applies_to_reserve_and_settle(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.005")  # hold becomes 1.01
        ledger.settle("a", "0.335")  # charge becomes 0.34, refund 0.67
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, D("0.34"))
        self.assertEqual(snap.available, D("9.66"))
        self.assertEqual(ledger.reconcile()["released"], "0.67")

    def test_cap_rounded_to_cents(self) -> None:
        self.assertEqual(WorkflowCostLedger("9.999").snapshot().cap, D("10.00"))

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(D("-0.01"))
        with self.assertRaises(InvalidAmountError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1.00")
        ledger.reserve("b", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("b", "-0.01")
        self.assertEqual(ledger.reconcile()["holds"], "1.00")


class TestPartialRefunds(unittest.TestCase):
    def test_partial_settlement_refunds_remainder(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "20.00")
        entry = ledger.settle("a", "7.25")
        self.assertEqual(entry.amount, D("7.25"))
        self.assertEqual(entry.released, D("12.75"))
        self.assertEqual(ledger.reconcile(), {
            "holds": "20.00",
            "settled": "7.25",
            "released": "12.75",
            "reserved": "0.00",
        })

    def test_refund_returns_budget_to_other_steps(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")  # fits only because 6.00 was refunded
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        entry = ledger.settle("a", "0")
        self.assertEqual(entry.released, D("3.00"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))

    def test_full_release_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        entry = ledger.release("a")
        self.assertEqual(entry.amount, D("3.00"))
        self.assertEqual(ledger.snapshot().available, D("10.00"))
        self.assertEqual(ledger.reconcile()["released"], "3.00")


class TestOverBudgetRefusal(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, D("7.00"))
        self.assertNotIn("b", ledger.open_holds())

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.snapshot().available, D("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")

    def test_refused_reservation_leaves_ledger_unchanged(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "5.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.audit_log(), [])
        ledger.reserve("a", "5.00")  # step id not burned by the refusal

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "10.00")
        with self.assertRaises(OverHoldError):
            ledger.settle("a", "10.01")
        # Hold is still open and the books still balance.
        self.assertEqual(ledger.open_holds(), {"a": D("10.00")})
        self.assertEqual(ledger.snapshot().settled, D("0.00"))
        ledger.reconcile()

    def test_charge_exactly_at_hold_is_accepted(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "10.00")
        entry = ledger.settle("a", "10.00")
        self.assertEqual(entry.released, D("0.00"))
        ledger.reconcile()

    def test_charge_above_hold_after_rounding_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "10.00")
        # 10.004 rounds to 10.00, which is not above the hold: accepted.
        ledger.settle("a", "10.004")
        self.assertEqual(ledger.snapshot().settled, D("10.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")

    def test_reserving_a_closed_step_again_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        ledger.reserve("b", "1.00")
        ledger.release("b")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("b", "1.00")

    def test_settling_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log(), [])

    def test_settling_twice_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1.00")
        ledger.reconcile()

    def test_release_after_settle_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "2.00")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")
        self.assertEqual(ledger.snapshot().settled, D("2.00"))

    def test_settle_after_release_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "5.00")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1.00")
        ledger.reconcile()

    def test_empty_step_id_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1.00")

    def test_all_refusals_are_ledger_errors(self) -> None:
        for exc in (
            DuplicateStepError,
            InvalidAmountError,
            OverBudgetError,
            OverHoldError,
            UnreservedStepError,
        ):
            self.assertTrue(issubclass(exc, LedgerError))


class TestReconciliationAfterEachStep(unittest.TestCase):
    def test_reconciles_through_every_kind_of_step(self) -> None:
        ledger = WorkflowCostLedger("100.00")

        ledger.reserve("below", "10.00")
        r = ledger.reconcile()
        self.assertEqual((r["holds"], r["reserved"]), ("10.00", "10.00"))

        ledger.settle("below", "6.00")  # charged below hold
        r = ledger.reconcile()
        self.assertEqual((r["settled"], r["released"], r["reserved"]),
                         ("6.00", "4.00", "0.00"))

        ledger.reserve("exact", "20.00")
        ledger.settle("exact", "20.00")  # charged exactly at hold
        r = ledger.reconcile()
        self.assertEqual((r["settled"], r["released"]), ("26.00", "4.00"))

        ledger.reserve("released", "15.00")
        ledger.release("released")  # released
        r = ledger.reconcile()
        self.assertEqual((r["released"], r["reserved"]), ("19.00", "0.00"))

        ledger.reserve("open", "12.00")  # still open
        r = ledger.reconcile()
        self.assertEqual(
            (r["holds"], r["settled"], r["released"], r["reserved"]),
            ("57.00", "26.00", "19.00", "12.00"),
        )

        with self.assertRaises(OverHoldError):  # refused charge above hold
            ledger.settle("open", "12.01")
        r = ledger.reconcile()
        self.assertEqual(r["reserved"], "12.00")
        self.assertEqual(r["holds"], "57.00")

        ledger.settle("open", "12.00")
        self.assertEqual(ledger.reconcile()["reserved"], "0.00")


class TestAuditAndDeterminism(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "10.00")
        ledger.reserve("b", "5.00")
        ledger.settle("a", "7.00")
        ledger.release("b")
        return ledger

    def test_audit_log_is_ordered(self) -> None:
        log = self._run().audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"),
             ("release", "b")],
        )
        self.assertEqual(log[2].amount, D("7.00"))
        self.assertEqual(log[2].released, D("3.00"))
        self.assertEqual(log[3].amount, D("5.00"))

    def test_audit_log_returns_copy(self) -> None:
        ledger = self._run()
        ledger.audit_log().clear()
        self.assertEqual(len(ledger.audit_log()), 4)

    def test_snapshot_and_log_are_deterministic(self) -> None:
        a, b = self._run(), self._run()
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.snapshot().to_dict(), {
            "cap": "100.00",
            "reserved": "0.00",
            "settled": "7.00",
            "available": "93.00",
        })
        self.assertEqual(
            [e.to_dict() for e in a.audit_log()],
            [e.to_dict() for e in b.audit_log()],
        )

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = self._run()
        with self.assertRaises(UnreservedStepError):
            ledger.settle("b", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        self.assertEqual(len(ledger.audit_log()), 4)


if __name__ == "__main__":
    unittest.main()
