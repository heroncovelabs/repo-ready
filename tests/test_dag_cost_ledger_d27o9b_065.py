import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_065 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("30.005"), Decimal("30.01"))
        self.assertEqual(to_cents("30.004"), Decimal("30.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_rejects_bad_values(self) -> None:
        for bad in (True, 1.5, None, "abc", "NaN", "Infinity", []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad)


class TestReservations(unittest.TestCase):
    def test_reserve_updates_snapshot(self) -> None:
        ledger = CostLedger("100")
        snap = ledger.reserve("build", "30.005")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("30.01"),
                settled=Decimal("0.00"),
                available=Decimal("69.99"),
            ),
        )
        self.assertEqual(
            snap.as_dict(),
            {"cap": "100.00", "reserved": "30.01", "settled": "0.00", "available": "69.99"},
        )

    def test_over_budget_refused(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "40")
        ledger.reserve("b", "50")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("c", "10.01")
        self.assertEqual(ledger.available, Decimal("10.00"))
        ledger.reserve("c", "10")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_zero_cap_and_zero_hold(self) -> None:
        ledger = CostLedger(0)
        ledger.reserve("free", "0")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("paid", "0.01")

    def test_duplicate_step_refused(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "5")
        self.assertEqual(ledger.reserved, Decimal("10.00"))

    def test_duplicate_after_settlement_refused(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "40")
        snap = ledger.settle("a", "25.555")
        self.assertEqual(snap.settled, Decimal("25.56"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("74.44"))
        self.assertEqual(ledger.released, Decimal("14.44"))
        self.assertEqual(
            [(e.action, e.amount) for e in ledger.audit_log()],
            [
                ("reserve", Decimal("40.00")),
                ("settle", Decimal("25.56")),
                ("refund", Decimal("14.44")),
            ],
        )

    def test_full_charge_has_no_refund_entry(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        ledger.settle("a", "20")
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        snap = ledger.settle("a", 0)
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("50.00"))

    def test_charge_over_hold_refused(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "20.01")
        self.assertEqual(ledger.reserved, Decimal("20.00"))

    def test_settled_frees_budget_for_next_step(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "90")
        ledger.settle("a", "10")
        ledger.reserve("b", "90")
        self.assertEqual(ledger.available, Decimal("0.00"))


class TestRelease(unittest.TestCase):
    def test_release_returns_hold(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "60")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("100.00"))
        self.assertEqual(ledger.released, Decimal("60.00"))
        self.assertEqual(ledger.audit_log()[-1], AuditEntry(2, "release", "a", Decimal("60.00")))


class TestInvalidInputs(unittest.TestCase):
    def test_bad_cap(self) -> None:
        for bad in (-1, "-0.01", "abc", 1.5, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger(bad)

    def test_negative_or_malformed_amounts(self) -> None:
        ledger = CostLedger("100")
        for bad in ("-1", -0.5, "x", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        ledger.reserve("a", "5")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.audit_log()[-1].action, "reserve")

    def test_tiny_negative_amount_refused_before_rounding(self) -> None:
        ledger = CostLedger("100")
        for bad in ("-0.004", Decimal("-0.001")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_bad_step_id(self) -> None:
        ledger = CostLedger("100")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")

    def test_step_id_is_stripped(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve(" build ", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("build", "1")


class TestInvalidTransitions(unittest.TestCase):
    def test_settle_unreserved(self) -> None:
        ledger = CostLedger("100")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")

    def test_release_unreserved(self) -> None:
        with self.assertRaises(UnreservedStepError):
            CostLedger("100").release("ghost")

    def test_settle_twice(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "5")

    def test_release_after_settle(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")

    def test_settle_after_release(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")

    def test_errors_share_base_class(self) -> None:
        for cls in (OverBudgetError, DuplicateStepError, UnreservedStepError, InvalidTransitionError):
            self.assertTrue(issubclass(cls, LedgerError))
            self.assertTrue(issubclass(cls, ValueError))

    def test_refused_operations_leave_log_unchanged(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        before = ledger.audit_log()
        for call in (
            lambda: ledger.reserve("b", "1"),
            lambda: ledger.reserve("a", "1"),
            lambda: ledger.settle("zz", "1"),
            lambda: ledger.release("zz"),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(ledger.audit_log(), before)


class TestAuditLog(unittest.TestCase):
    def test_ordered_sequence_numbers(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "4")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log(),
            (
                AuditEntry(1, "reserve", "a", Decimal("10.00")),
                AuditEntry(2, "reserve", "b", Decimal("20.00")),
                AuditEntry(3, "settle", "a", Decimal("4.00")),
                AuditEntry(4, "refund", "a", Decimal("6.00")),
                AuditEntry(5, "release", "b", Decimal("20.00")),
            ),
        )

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = CostLedger("25.00")
            ledger.reserve("x", "7.125")
            return ledger.snapshot().as_dict()

        self.assertEqual(run(), run())
        self.assertEqual(run()["available"], "17.87")


if __name__ == "__main__":
    unittest.main()
