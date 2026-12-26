import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_041 import (
    AuditEntry,
    BalanceSnapshot,
    DagCostLedger,
    DuplicateStepError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005", "x"), Decimal("1.01"))
        self.assertEqual(to_cents("2.674", "x"), Decimal("2.67"))
        self.assertEqual(to_cents(3, "x"), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.5"), "x"), Decimal("0.50"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0", "x"), Decimal("0.00"))

    def test_rejects_bad_values(self) -> None:
        for bad in (1.5, True, None, "abc", "NaN", "Infinity", "-0.01", -1, [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad, "x")


class TestLedgerBalances(unittest.TestCase):
    def test_fresh_ledger_snapshot(self) -> None:
        ledger = DagCostLedger("100")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("100.00"),
            ),
        )
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap_usd": "100.00",
                "reserved_usd": "0.00",
                "settled_usd": "0.00",
                "available_usd": "100.00",
            },
        )

    def test_reserve_then_partial_refund_on_settle(self) -> None:
        ledger = DagCostLedger("100.00")
        self.assertEqual(ledger.reserve("a", "30.00"), Decimal("30.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("70.00"))
        ledger.reserve("b", "50.005")
        self.assertEqual(ledger.snapshot().reserved, Decimal("80.01"))
        settlement = ledger.settle("a", "12.345")
        self.assertEqual(settlement.held, Decimal("30.00"))
        self.assertEqual(settlement.charged, Decimal("12.35"))
        self.assertEqual(settlement.released, Decimal("17.65"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("50.01"))
        self.assertEqual(snap.settled, Decimal("12.35"))
        self.assertEqual(snap.available, Decimal("37.64"))

    def test_settle_at_full_hold_refunds_nothing(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        settlement = ledger.settle("a", "4")
        self.assertEqual(settlement.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("6.00"))

    def test_settle_above_hold_draws_excess(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        settlement = ledger.settle("a", "5")
        self.assertEqual(settlement.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_release_frees_hold(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "6")
        self.assertEqual(ledger.release("a"), Decimal("6.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        ledger.reserve("b", "10")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_zero_cap_and_zero_hold(self) -> None:
        ledger = DagCostLedger(0)
        ledger.reserve("a", "0")
        self.assertEqual(ledger.settle("a", "0").released, Decimal("0.00"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.01")


class TestRefusals(unittest.TestCase):
    def test_over_budget_refused_without_change(self) -> None:
        ledger = DagCostLedger("20")
        ledger.reserve("a", "15")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "5.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("15.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "5")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_excess_over_budget_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "6")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_duplicate_reservation_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")

    def test_double_settle_and_release_after_settle_refused(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")

    def test_release_unreserved_refused(self) -> None:
        ledger = DagCostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")

    def test_negative_and_malformed_amounts_refused(self) -> None:
        ledger = DagCostLedger("10")
        for bad in ("-1", -1, "abc", 1.0, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log, ())

    def test_invalid_cap_refused(self) -> None:
        for bad in ("-5", "x", 2.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                DagCostLedger(bad)

    def test_blank_step_id_refused(self) -> None:
        ledger = DagCostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(DuplicateStepError, LedgerError))
        self.assertTrue(issubclass(UnreservedStepError, LedgerError))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries(self) -> None:
        ledger = DagCostLedger("100")
        ledger.reserve("a", "30")
        ledger.reserve("b", "50.005")
        ledger.settle("a", "12.345")
        ledger.release("b")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "a", Decimal("30.00")),
                AuditEntry(2, "reserve", "b", Decimal("50.01")),
                AuditEntry(3, "settle", "a", Decimal("12.35")),
                AuditEntry(4, "refund", "a", Decimal("17.65")),
                AuditEntry(5, "release", "b", Decimal("50.01")),
            ),
        )

    def test_step_id_is_stripped(self) -> None:
        ledger = DagCostLedger("10")
        ledger.reserve(" build ", "1")
        self.assertEqual(ledger.audit_log[0].step_id, "build")
        ledger.settle("build", "1")

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> tuple:
            ledger = DagCostLedger("50")
            ledger.reserve("x", "10.10")
            ledger.reserve("y", "20.20")
            ledger.settle("x", "9.99")
            return ledger.snapshot(), ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
