import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_129 import (
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)


def make_ledger(cap: object = "10.00") -> WorkflowCostLedger:
    return WorkflowCostLedger("wf-1", cap)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("0.125"), Decimal("0.13"))
        self.assertEqual(to_cents(Decimal("2.5")), Decimal("2.50"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_strips_whitespace_in_strings(self) -> None:
        self.assertEqual(to_cents("  4.10 "), Decimal("4.10"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("", "abc", "-0.01", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))


class TestConstruction(unittest.TestCase):
    def test_invalid_workflow_id(self) -> None:
        for bad in ("", "   ", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                WorkflowCostLedger(bad, "1.00")  # type: ignore[arg-type]

    def test_invalid_cap(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("wf", "-1")
        with self.assertRaises(TypeError):
            WorkflowCostLedger("wf", 1.0)

    def test_initial_snapshot(self) -> None:
        snap = make_ledger("10").snapshot()
        self.assertEqual(snap.cap, Decimal("10.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(
            snap.as_dict(),
            {
                "workflow_id": "wf-1",
                "cap_usd": "10.00",
                "reserved_usd": "0.00",
                "settled_usd": "0.00",
                "available_usd": "10.00",
            },
        )


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = make_ledger("10.00")
        ledger.reserve("fetch", "4.00")
        snap = ledger.reserve("embed", "3.00")
        self.assertEqual(snap.reserved, Decimal("7.00"))
        self.assertEqual(snap.available, Decimal("3.00"))

        snap = ledger.settle("fetch", "2.50")
        self.assertEqual(snap.settled, Decimal("2.50"))
        self.assertEqual(snap.reserved, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("4.50"))

        hold = ledger.hold("fetch")
        self.assertIsNotNone(hold)
        assert hold is not None
        self.assertEqual(hold.status, "settled")
        self.assertEqual(hold.refunded, Decimal("1.50"))

    def test_settle_exact_hold_has_no_refund_entry(self) -> None:
        ledger = make_ledger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_settle_at_zero_refunds_whole_hold(self) -> None:
        ledger = make_ledger("5")
        ledger.reserve("a", "2")
        snap = ledger.settle("a", 0)
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_rounding_applies_to_holds_and_charges(self) -> None:
        ledger = make_ledger("1.00")
        ledger.reserve("a", "0.336")
        ledger.settle("a", "0.334")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.33"))
        self.assertEqual(snap.available, Decimal("0.67"))
        self.assertEqual(ledger.audit_log()[-1].amount, Decimal("0.01"))

    def test_exact_cent_sums_have_no_float_drift(self) -> None:
        ledger = make_ledger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestRelease(unittest.TestCase):
    def test_release_returns_hold_to_budget(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        hold = ledger.hold("a")
        assert hold is not None
        self.assertEqual(hold.status, "released")
        self.assertEqual(hold.refunded, Decimal("6.00"))


class TestOverBudget(unittest.TestCase):
    def test_reserve_beyond_cap_refused_and_state_unchanged(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.01")
        self.assertIsNone(ledger.hold("b"))
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reserve_exactly_available_is_allowed(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        hold = ledger.hold("a")
        assert hold is not None
        self.assertEqual(hold.status, "reserved")

    def test_settled_charges_reduce_budget_for_later_steps(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "9")
        ledger.settle("a", "9")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_negative_amounts_rejected(self) -> None:
        ledger = make_ledger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "abc")
        self.assertEqual(ledger.audit_log(), ())


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve(" a ", "1")

    def test_duplicate_even_after_settlement(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = make_ledger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_settle_twice_refused(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0.50")

    def test_release_unreserved_or_closed_refused(self) -> None:
        ledger = make_ledger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0")

    def test_empty_step_id_rejected(self) -> None:
        ledger = make_ledger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")
        with self.assertRaises(TypeError):
            ledger.reserve(7, "1")  # type: ignore[arg-type]

    def test_all_refusals_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(DuplicateReservationError, LedgerError))
        self.assertTrue(issubclass(InvalidTransitionError, LedgerError))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")
        ledger.settle("a", "1.25")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "a", Decimal("4.00")),
                (2, "reserve", "b", Decimal("2.00")),
                (3, "settle", "a", Decimal("1.25")),
                (4, "refund", "a", Decimal("2.75")),
                (5, "release", "b", Decimal("2.00")),
            ],
        )

    def test_holds_listed_by_step_id(self) -> None:
        ledger = make_ledger("10")
        ledger.reserve("z", "1")
        ledger.reserve("m", "1")
        self.assertEqual([h.step_id for h in ledger.holds()], ["m", "z"])
        self.assertIsNone(ledger.hold("missing"))


if __name__ == "__main__":
    unittest.main()
