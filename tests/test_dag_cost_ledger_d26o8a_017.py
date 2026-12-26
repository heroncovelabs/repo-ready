import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_017 import (
    BudgetExceededError,
    CostLedger,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005", "x"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004", "x"), Decimal("1.00"))
        self.assertEqual(to_cents("0.125", "x"), Decimal("0.13"))
        self.assertEqual(to_cents(3, "x"), Decimal("3.00"))

    def test_rejects_float_bool_and_garbage(self) -> None:
        for bad in (1.5, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad, "x")


class TestConstruction(unittest.TestCase):
    def test_invalid_workflow_and_cap(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("  ", "10")
        with self.assertRaises(LedgerError):
            CostLedger("wf", "-0.01")
        with self.assertRaises(LedgerError):
            CostLedger("wf", 10.0)

    def test_zero_cap_allowed(self) -> None:
        ledger = CostLedger("wf", "0")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("wf", "10.00")
        self.assertEqual(ledger.reserve("extract", "4.00"), Decimal("4.00"))
        released = ledger.settle("extract", "2.50")
        self.assertEqual(released, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, Decimal("10.00"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.50"))
        self.assertEqual(snap.available_usd, Decimal("7.50"))
        self.assertEqual(ledger.released_total(), Decimal("1.50"))

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = CostLedger("wf", "5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_settle_zero_releases_full_hold(self) -> None:
        ledger = CostLedger("wf", "5")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", 0), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("5.00"))

    def test_cent_rounding_of_amounts(self) -> None:
        ledger = CostLedger("wf", "1.00")
        self.assertEqual(ledger.reserve("a", "0.333"), Decimal("0.33"))
        self.assertEqual(ledger.settle("a", "0.324"), Decimal("0.01"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("0.32"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.68"))

    def test_reserve_cap_exactly_allowed(self) -> None:
        ledger = CostLedger("wf", "3.00")
        ledger.reserve("a", "1.00")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))


class TestRefusals(unittest.TestCase):
    def test_over_budget_reservation_refused_and_ledger_unchanged(self) -> None:
        ledger = CostLedger("wf", "5.00")
        ledger.reserve("a", "4.00")
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("wf", "5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settle_over_hold_refused(self) -> None:
        ledger = CostLedger("wf", "5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "1.01")
        self.assertTrue(ledger.snapshot().reserved_usd == Decimal("1.00"))

    def test_negative_amounts_rejected(self) -> None:
        ledger = CostLedger("wf", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("wf", "5.00")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve(" a ", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "0.50")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("wf", "5.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("wf", "5.00")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("1.00"))

    def test_empty_step_name_refused(self) -> None:
        ledger = CostLedger("wf", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1")
        with self.assertRaises(LedgerError):
            ledger.settle(None, "1")  # type: ignore[arg-type]


class TestSnapshotAndAudit(unittest.TestCase):
    def test_snapshot_fields_for_mixed_workflow(self) -> None:
        ledger = CostLedger("wf", "10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.25")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("2.00"))
        self.assertEqual(snap.settled_usd, Decimal("1.25"))
        self.assertEqual(snap.available_usd, Decimal("6.75"))

    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("wf", "10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "1.25")
        log = ledger.audit_log()
        self.assertEqual(
            [(e.seq, e.action, e.step, e.amount_usd) for e in log],
            [
                (1, "reserve", "a", Decimal("3.00")),
                (2, "reserve", "b", Decimal("2.00")),
                (3, "settle", "a", Decimal("1.25")),
                (4, "release", "a", Decimal("1.75")),
            ],
        )

    def test_identical_state_gives_equal_snapshots(self) -> None:
        first = CostLedger("wf", "4.00")
        second = CostLedger("wf", "4.00")
        for ledger in (first, second):
            ledger.reserve("a", "1.10")
            ledger.settle("a", "0.90")
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log(), second.audit_log())


if __name__ == "__main__":
    unittest.main()
