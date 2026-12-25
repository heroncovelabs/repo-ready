import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_247 import (
    CostLedger,
    CostLedgerError,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("2"), Decimal("2.00"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))

    def test_rejects_float_bool_and_bad_strings(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents(1.5)
        with self.assertRaises(InvalidAmountError):
            to_cents(True)
        with self.assertRaises(InvalidAmountError):
            to_cents("abc")
        with self.assertRaises(InvalidAmountError):
            to_cents(None)

    def test_rejects_non_finite_and_negative(self) -> None:
        with self.assertRaises(InvalidAmountError):
            to_cents("NaN")
        with self.assertRaises(InvalidAmountError):
            to_cents("Infinity")
        with self.assertRaises(InvalidAmountError):
            to_cents("-0.01")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(CostLedgerError, ValueError))


class TestLedgerBasics(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("10.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.to_dict(), {
            "cap_usd": "10.00",
            "reserved_usd": "0.00",
            "settled_usd": "0.00",
            "available_usd": "10.00",
        })

    def test_invalid_cap_rejected(self) -> None:
        with self.assertRaises(InvalidAmountError):
            CostLedger("-1")
        with self.assertRaises(InvalidAmountError):
            CostLedger(5.0)

    def test_zero_cap_allowed(self) -> None:
        self.assertEqual(CostLedger(0).snapshot().available_usd, Decimal("0.00"))

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("a", "4.00"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("4.00"))
        self.assertEqual(snap.available_usd, Decimal("6.00"))

        released = ledger.settle("a", "2.50")
        self.assertEqual(released, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.50"))
        self.assertEqual(snap.available_usd, Decimal("7.50"))
        ledger.reconcile()

    def test_settle_at_full_hold_refunds_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settle_zero_refunds_full_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", "0"), Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("5.00"))

    def test_release_returns_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.release("a"), Decimal("3.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("5.00"))
        ledger.reconcile()

    def test_multi_step_workflow_reconciles(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.30")
        ledger.reserve("b", "0.30")
        ledger.reserve("c", "0.40")
        ledger.settle("a", "0.10")
        ledger.release("b")
        ledger.settle("c", "0.40")
        snap = ledger.reconcile()
        self.assertEqual(snap.settled_usd, Decimal("0.50"))
        self.assertEqual(snap.available_usd, Decimal("0.50"))


class TestOverBudget(unittest.TestCase):
    def test_reserve_past_cap_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        # refused reservation leaves no trace
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])
        self.assertEqual(ledger.snapshot().available_usd, Decimal("3.00"))

    def test_reserve_exactly_cap_allowed(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "10.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "9.00")
        ledger.settle("a", "9.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1.00")

    def test_rounding_can_push_over_cap(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.99")
        # 0.005 rounds half-up to 0.01, which exactly fits the remaining 0.01.
        ledger.reserve("b", "0.005")
        # 0.015 rounds half-up to 0.02, which exceeds the remaining 0.00.
        with self.assertRaises(OverBudgetError):
            ledger.reserve("c", "0.015")

    def test_settle_actual_above_hold_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        # step is still held after the refused settlement
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))
        ledger.settle("a", "2.00")


class TestRounding(unittest.TestCase):
    def test_hold_rounded_to_cents(self) -> None:
        ledger = CostLedger("1.00")
        self.assertEqual(ledger.reserve("a", "0.333"), Decimal("0.33"))
        self.assertEqual(ledger.reserve("b", "0.335"), Decimal("0.34"))
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("0.67"))

    def test_settle_rounded_to_cents_and_refund_exact(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.10")
        self.assertEqual(ledger.settle("a", "0.045"), Decimal("0.05"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled_usd, Decimal("0.05"))
        self.assertEqual(snap.available_usd, Decimal("0.95"))

    def test_no_float_drift_over_many_steps(self) -> None:
        ledger = CostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("extra", "0.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.01")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_or_release_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("b", "1")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")

    def test_release_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_settle_or_release_after_release_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_empty_step_id_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None):
            with self.assertRaises(CostLedgerError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]

    def test_refused_operations_do_not_change_state(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        before = ledger.snapshot()
        before_log = ledger.audit_log()
        for call in (
            lambda: ledger.reserve("a", "1"),
            lambda: ledger.settle("zzz", "1"),
            lambda: ledger.reserve("b", "-1"),
        ):
            with self.assertRaises(CostLedgerError):
                call()
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.audit_log(), before_log)


class TestAuditAndSnapshots(unittest.TestCase):
    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "1.25")
        ledger.reserve("b", "2")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual([e.action for e in log],
                         ["open", "reserve", "settle", "reserve", "release"])
        self.assertEqual(log[2].step_id, "a")
        self.assertEqual(log[2].amount_usd, Decimal("1.25"))
        self.assertEqual(log[2].released_usd, Decimal("2.75"))
        self.assertEqual(log[2].available_usd, Decimal("8.75"))
        self.assertEqual(log[4].available_usd, Decimal("8.75"))

    def test_audit_log_is_copy(self) -> None:
        ledger = CostLedger("10")
        ledger.audit_log().clear()
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list:
            ledger = CostLedger("3.00")
            ledger.reserve("x", "1.10")
            ledger.reserve("y", "0.333")
            ledger.settle("x", "0.995")
            return [e for e in ledger.audit_log()] + [ledger.snapshot()]

        self.assertEqual(run(), run())

    def test_snapshot_fields(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "1")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, Decimal("10.00"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("1.00"))
        self.assertEqual(snap.available_usd, Decimal("9.00"))
        self.assertIsInstance(snap.cap_usd, Decimal)


if __name__ == "__main__":
    unittest.main()
