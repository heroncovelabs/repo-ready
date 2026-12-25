import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_017 import (
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    UnknownStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("12.345"), Decimal("12.35"))
        self.assertEqual(to_cents("12.344"), Decimal("12.34"))
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))

    def test_accepts_int_and_decimal(self) -> None:
        self.assertEqual(to_cents(7), Decimal("7.00"))
        self.assertEqual(to_cents(Decimal("3.1")), Decimal("3.10"))

    def test_rejects_floats_bools_and_other_types(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad)

    def test_rejects_empty_malformed_negative_and_non_finite(self) -> None:
        for bad in ("", "   ", "abc", "-0.01", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad)

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(InvalidAmountError, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestCostLedgerReserve(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log(), ())

    def test_invalid_cap_rejected(self) -> None:
        for bad in ("-1", 0.5, "x", ""):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                CostLedger(bad)

    def test_reserve_updates_balances_and_logs(self) -> None:
        ledger = CostLedger("10.00")
        hold = ledger.reserve("fetch", "3.005")
        self.assertEqual(hold.step_id, "fetch")
        self.assertEqual(hold.hold_usd, Decimal("3.01"))
        self.assertEqual(hold.state, "reserved")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("3.01"))
        self.assertEqual(snap.available_usd, Decimal("6.99"))
        (entry,) = ledger.audit_log()
        self.assertEqual(entry.seq, 1)
        self.assertEqual(entry.action, "reserve")
        self.assertEqual(entry.step_id, "fetch")
        self.assertEqual(entry.amount_usd, Decimal("3.01"))
        self.assertEqual(entry.available_after_usd, Decimal("6.99"))

    def test_reserve_exactly_cap_allowed(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_over_budget_refused_and_ledger_unchanged(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log()), 1)
        with self.assertRaises(UnknownStepError):
            ledger.hold("b")

    def test_negative_and_malformed_reserve_rejected(self) -> None:
        ledger = CostLedger("5")
        for bad in ("-1", "", "free", 2.5):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_empty_or_non_string_step_rejected(self) -> None:
        ledger = CostLedger("5")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(InvalidAmountError):
                ledger.reserve(bad, "1")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "0.50")
        self.assertEqual(len(ledger.audit_log()), 2)

    def test_step_id_is_stripped(self) -> None:
        ledger = CostLedger("5")
        self.assertEqual(ledger.reserve(" a ", "1").step_id, "a")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")


class TestCostLedgerSettleAndRelease(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("build", "4.00")
        settled = ledger.settle("build", "2.75")
        self.assertEqual(settled.state, "settled")
        self.assertEqual(settled.hold_usd, Decimal("4.00"))
        self.assertEqual(settled.settled_usd, Decimal("2.75"))
        self.assertEqual(settled.released_usd, Decimal("1.25"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.75"))
        self.assertEqual(snap.available_usd, Decimal("7.25"))
        self.assertEqual(ledger.audit_log()[-1].action, "settle")
        self.assertEqual(ledger.audit_log()[-1].amount_usd, Decimal("2.75"))

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "1.00")
        settled = ledger.settle("s", "0.335")
        self.assertEqual(settled.settled_usd, Decimal("0.34"))
        self.assertEqual(settled.released_usd, Decimal("0.66"))

    def test_settle_for_zero_refunds_full_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "2")
        settled = ledger.settle("s", "0")
        self.assertEqual(settled.released_usd, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("10.00"))

    def test_settle_full_hold_leaves_no_refund(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "2")
        settled = ledger.settle("s", "2")
        self.assertEqual(settled.released_usd, Decimal("0.00"))

    def test_settle_over_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("s", "2.01")
        self.assertEqual(ledger.hold("s").state, "reserved")
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1")

    def test_settle_twice_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "2")
        ledger.settle("s", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("s", "1")
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("1.00"))

    def test_settle_after_release_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "2")
        ledger.release("s")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("s", "1")

    def test_negative_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "2")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("s", "-0.01")
        self.assertEqual(ledger.hold("s").state, "reserved")

    def test_release_returns_full_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.33")
        released = ledger.release("a")
        self.assertEqual(released.state, "released")
        self.assertEqual(released.released_usd, Decimal("3.33"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))
        self.assertEqual(ledger.audit_log()[-1].action, "release")

    def test_release_unknown_or_twice_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.release("nope")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_release_settled_step_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")


class TestCostLedgerWorkflow(unittest.TestCase):
    def test_multi_step_reconciliation(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("extract", "3.00")
        ledger.reserve("transform", "4.00")
        ledger.reserve("load", "2.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("1.00"))
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("notify", "1.01")
        ledger.settle("extract", "2.50")
        ledger.release("load")
        ledger.settle("transform", "3.999")
        snap = ledger.snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("6.50"),
                available_usd=Decimal("3.50"),
            ),
        )
        self.assertEqual(
            [(e.seq, e.action, e.step_id) for e in ledger.audit_log()],
            [
                (1, "reserve", "extract"),
                (2, "reserve", "transform"),
                (3, "reserve", "load"),
                (4, "settle", "extract"),
                (5, "release", "load"),
                (6, "settle", "transform"),
            ],
        )
        self.assertEqual(
            [e.available_after_usd for e in ledger.audit_log()],
            [
                Decimal("7.00"),
                Decimal("3.00"),
                Decimal("1.00"),
                Decimal("1.50"),
                Decimal("3.50"),
                Decimal("3.50"),
            ],
        )

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> tuple:
            ledger = CostLedger("7.77")
            ledger.reserve("x", "1.11")
            ledger.reserve("y", "2.22")
            ledger.settle("x", "0.10")
            return ledger.snapshot(), ledger.audit_log()

        self.assertEqual(run(), run())

    def test_hold_lookup(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "1")
        self.assertEqual(ledger.hold("a").hold_usd, Decimal("1.00"))
        with self.assertRaises(UnknownStepError):
            ledger.hold("b")


if __name__ == "__main__":
    unittest.main()
