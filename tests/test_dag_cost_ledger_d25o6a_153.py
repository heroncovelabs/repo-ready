import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_153 import (
    BalanceSnapshot,
    CostLedger,
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005", "x"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004", "x"), Decimal("1.00"))
        self.assertEqual(to_cents("2.675", "x"), Decimal("2.68"))

    def test_accepts_int_and_decimal(self) -> None:
        self.assertEqual(to_cents(3, "x"), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("0.1"), "x"), Decimal("0.10"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (0.1, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad, "x")

    def test_rejects_malformed_and_non_finite(self) -> None:
        for bad in ("abc", "", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_cents(bad, "x")


class TestCostLedgerReserve(unittest.TestCase):
    def test_reserve_updates_snapshot(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "2.50"), Decimal("2.50"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("2.50"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("7.50"),
            ),
        )

    def test_hold_is_rounded_to_cents(self) -> None:
        ledger = CostLedger(1)
        self.assertEqual(ledger.reserve("a", "0.005"), Decimal("0.01"))
        self.assertEqual(ledger.available_usd, Decimal("0.99"))

    def test_hold_equal_to_available_is_allowed(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.available_usd, Decimal("0.00"))

    def test_zero_hold_allowed(self) -> None:
        ledger = CostLedger("5")
        self.assertEqual(ledger.reserve("a", 0), Decimal("0.00"))

    def test_over_budget_refused_and_ledger_unchanged(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.available_usd, Decimal("1.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_rejects_negative_amount(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        with self.assertRaises(ValueError):
            CostLedger("-1")

    def test_rejects_duplicate_step(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve(" a ", "1")

    def test_rejects_step_already_settled(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_rejects_empty_step_id(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]


class TestCostLedgerSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("build", "3.00")
        released = ledger.settle("build", "1.25")
        self.assertEqual(released, Decimal("1.75"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("1.25"),
                available_usd=Decimal("8.75"),
            ),
        )

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))
        self.assertEqual(ledger.available_usd, Decimal("8.00"))

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        self.assertEqual(ledger.settle("a", "0.333"), Decimal("0.67"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("0.33"))

    def test_zero_actual_refunds_whole_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.settle("a", "0"), Decimal("4.00"))
        self.assertEqual(ledger.available_usd, Decimal("10.00"))

    def test_charge_above_hold_refused_and_hold_kept(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))
        self.assertEqual(ledger.settle("a", "2"), Decimal("0.00"))

    def test_rejects_negative_actual(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))

    def test_settling_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1")

    def test_settling_twice_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("1.00"))


class TestCostLedgerWorkflow(unittest.TestCase):
    def test_multi_step_workflow_balances(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("extract", "4.00")
        ledger.reserve("transform", "3.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("load", "3.01")
        ledger.settle("extract", "3.10")
        ledger.reserve("load", "2.90")
        ledger.settle("transform", "3.00")
        ledger.settle("load", "1.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("7.10"))
        self.assertEqual(snap.available_usd, Decimal("2.90"))

    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "1")
        ledger.settle("a", "0.50")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a"])
        self.assertEqual(log[2].amount_usd, Decimal("0.50"))
        self.assertEqual(log[2].released_usd, Decimal("1.50"))
        self.assertEqual(log[0].released_usd, Decimal("0.00"))

    def test_refused_operations_are_not_logged(self) -> None:
        ledger = CostLedger("1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_error_types_share_base(self) -> None:
        for err in (OverBudgetError, DuplicateReservationError, UnreservedStepError):
            self.assertTrue(issubclass(err, LedgerError))


if __name__ == "__main__":
    unittest.main()
