import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_153 import (
    BudgetExceededError,
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    UnknownStepError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005", "x"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004", "x"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("2.5"), "x"), Decimal("2.50"))
        self.assertEqual(to_cents(3, "x"), Decimal("3.00"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0", "x"), Decimal("0.00"))

    def test_rejects_bad_values(self) -> None:
        bad_values = [None, True, 1.5, "abc", "", "NaN", "Infinity", "-0.01", Decimal("-1")]
        for bad in bad_values:
            with self.subTest(value=bad), self.assertRaises(InvalidAmountError):
                to_cents(bad, "x")


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        self.assertEqual(ledger.reserve("build", "4.00"), Decimal("4.00"))
        remainder = ledger.settle("build", "2.50")
        self.assertEqual(remainder, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, Decimal("10.00"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.50"))
        self.assertEqual(snap.released_usd, Decimal("1.50"))
        self.assertEqual(snap.available_usd, Decimal("7.50"))

    def test_exact_cent_rounding_on_charge(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.333")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("0.33"))
        self.assertEqual(ledger.settle("a", "0.325"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("0.33"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.67"))

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 5)
        self.assertEqual(ledger.settle("a", 5), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().released_usd, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_multi_step_balances(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("lint", "2.00")
        ledger.reserve("test", "8.00")
        ledger.settle("lint", "1.25")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("8.00"))
        self.assertEqual(snap.settled_usd, Decimal("1.25"))
        self.assertEqual(snap.released_usd, Decimal("0.75"))
        self.assertEqual(snap.available_usd, Decimal("10.75"))
        self.assertEqual(ledger.open_steps(), ("test",))

    def test_release_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("deploy", "3.00")
        self.assertEqual(ledger.release("deploy"), Decimal("3.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.available_usd, Decimal("3.00"))
        self.assertEqual(snap.released_usd, Decimal("3.00"))
        self.assertEqual(ledger.open_steps(), ())

    def test_step_id_is_stripped(self) -> None:
        ledger = WorkflowCostLedger(1)
        ledger.reserve(" a ", 1)
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", 0)


class TestBudgetRefusal(unittest.TestCase):
    def test_reserve_over_cap_refused_and_unchanged(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("6.00"))
        self.assertEqual(snap.available_usd, Decimal("4.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reserve_exactly_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "0.01")

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("1.00"))
        self.assertTrue(ledger.open_steps() == ("a",))

    def test_zero_cap_refuses_any_positive_hold(self) -> None:
        ledger = WorkflowCostLedger("0")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "0.01")
        self.assertEqual(ledger.reserve("free", "0"), Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(InvalidAmountError):
            ledger.reserve("a", "-1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(InvalidAmountError):
            ledger.settle("a", "-0.01")
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_invalid_cap_rejected(self) -> None:
        for bad in (-1, "abc", 2.5, None):
            with self.subTest(cap=bad), self.assertRaises(InvalidAmountError):
                WorkflowCostLedger(bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_is_duplicate(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.settle("ghost", "1")

    def test_double_settle_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("1.00"))

    def test_release_unreserved_or_settled_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(UnknownStepError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(UnknownStepError):
            ledger.settle("a", "0")

    def test_empty_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("", "   ", None, 7):
            with self.subTest(step=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]

    def test_errors_are_ledger_errors(self) -> None:
        for cls in (
            InvalidAmountError,
            DuplicateStepError,
            UnknownStepError,
            InvalidTransitionError,
            BudgetExceededError,
        ):
            self.assertTrue(issubclass(cls, LedgerError))


class TestSnapshotAndAudit(unittest.TestCase):
    def test_empty_ledger_snapshot(self) -> None:
        snap = WorkflowCostLedger("2.5").snapshot()
        self.assertEqual(
            snap.as_dict(),
            {
                "cap_usd": "2.50",
                "reserved_usd": "0.00",
                "settled_usd": "0.00",
                "released_usd": "0.00",
                "available_usd": "2.50",
            },
        )

    def test_audit_log_is_ordered(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", Decimal("3.00")),
                ("reserve", "b", Decimal("2.00")),
                ("settle", "a", Decimal("1.00")),
                ("release", "a", Decimal("2.00")),
                ("release", "b", Decimal("2.00")),
            ],
        )

    def test_snapshot_identity_holds(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "33.33")
        ledger.reserve("b", "10.10")
        ledger.settle("a", "20.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, snap.reserved_usd + snap.settled_usd + snap.available_usd)
        self.assertEqual(snap.reserved_usd, Decimal("10.10"))
        self.assertEqual(snap.settled_usd, Decimal("20.01"))
        self.assertEqual(snap.released_usd, Decimal("13.32"))
        self.assertEqual(snap.available_usd, Decimal("69.89"))

    def test_failed_operations_leave_no_log(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2")
        with self.assertRaises(UnknownStepError):
            ledger.release("a")
        self.assertEqual(ledger.audit_log(), ())


if __name__ == "__main__":
    unittest.main()
