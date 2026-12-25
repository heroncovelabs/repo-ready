import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_135 import (
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    OverBudgetError,
)


class TestCentRounding(unittest.TestCase):
    def test_cap_rounds_half_up_to_cents(self) -> None:
        ledger = CostLedger("100.005")
        self.assertEqual(ledger.snapshot().cap_usd, Decimal("100.01"))

    def test_reservation_rounds_half_up(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "10.004")
        ledger.reserve("b", "10.005")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("20.01"))
        self.assertEqual(snap.available_usd, Decimal("29.99"))

    def test_int_and_decimal_inputs_accepted(self) -> None:
        ledger = CostLedger(Decimal("10"))
        ledger.reserve("a", 3)
        self.assertEqual(ledger.snapshot().available_usd, Decimal("7.00"))

    def test_decimal_sum_is_exact(self) -> None:
        ledger = CostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("1.00"))
        self.assertEqual(snap.available_usd, Decimal("0.00"))


class TestSettlementAndRelease(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("20.00")
        ledger.reserve("fetch", "10.00")
        released = ledger.settle("fetch", "7.25")
        self.assertEqual(released, Decimal("2.75"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("20.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("7.25"),
                available_usd=Decimal("12.75"),
            ),
        )

    def test_settle_exact_hold_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        released = ledger.settle("a", "1.005")
        self.assertEqual(released, Decimal("2.99"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("1.01"))

    def test_release_frees_full_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        self.assertEqual(ledger.release("a"), Decimal("6.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))

    def test_released_step_can_be_reserved_again_only_if_unsettled(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        ledger.release("a")
        ledger.reserve("a", "8")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("8.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("6.00"))
        self.assertEqual(snap.available_usd, Decimal("4.00"))
        self.assertNotIn("b", [e.step for e in ledger.audit_log()])

    def test_reservation_exactly_available_allowed(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settlement_above_hold_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("0.00"))

    def test_over_budget_is_a_ledger_error(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))


class TestInvalidInputs(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")

    def test_malformed_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in (1.5, True, None, "abc", "NaN", "Infinity", "", [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_invalid_cap_rejected(self) -> None:
        for bad in (None, "ten", 2.5, "-0.01"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger(bad)

    def test_empty_step_name_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("1.00"))

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")

    def test_settling_twice_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("2.00"))

    def test_release_unreserved_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")


class TestSnapshotAndAudit(unittest.TestCase):
    def test_empty_ledger_snapshot(self) -> None:
        self.assertEqual(
            CostLedger("7.5").snapshot(),
            BalanceSnapshot(
                cap_usd=Decimal("7.50"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("7.50"),
            ),
        )

    def test_audit_log_is_ordered(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "1.50")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].amount_usd, Decimal("1.50"))
        self.assertEqual(log[2].released_usd, Decimal("2.50"))
        self.assertEqual(log[3].released_usd, Decimal("3.00"))
        self.assertEqual(log[0].released_usd, Decimal("0.00"))

    def test_refused_operations_not_logged(self) -> None:
        ledger = CostLedger("1")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log(), ())

    def test_snapshot_invariant_holds(self) -> None:
        ledger = CostLedger("25.00")
        ledger.reserve("a", "9.99")
        ledger.reserve("b", "5.01")
        ledger.settle("a", "4.33")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd + snap.settled_usd + snap.available_usd, snap.cap_usd)
        self.assertEqual(snap.available_usd, Decimal("15.66"))


if __name__ == "__main__":
    unittest.main()
