import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_041 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    StepHold,
)


class TestMoneyParsing(unittest.TestCase):
    def test_cap_quantized_half_up_to_cents(self) -> None:
        self.assertEqual(CostLedger("10.005").cap, Decimal("10.01"))
        self.assertEqual(CostLedger("10.004").cap, Decimal("10.00"))
        self.assertEqual(CostLedger(5).cap, Decimal("5.00"))
        self.assertEqual(CostLedger(Decimal("2.5")).cap, Decimal("2.50"))

    def test_rejects_float_bool_and_none(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("abc", "", "-1", "NaN", "Infinity", Decimal("-0.01")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger(bad)

    def test_zero_cap_is_allowed(self) -> None:
        self.assertEqual(CostLedger(0).snapshot().available, Decimal("0.00"))

    def test_rounding_on_reserve(self) -> None:
        ledger = CostLedger("10")
        hold = ledger.reserve("a", "1.005")
        self.assertEqual(hold.amount, Decimal("1.01"))
        self.assertEqual(ledger.snapshot().available, Decimal("8.99"))


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        hold = ledger.settle("fetch", "2.50")
        self.assertEqual(
            hold,
            StepHold(
                step="fetch",
                amount=Decimal("4.00"),
                state="settled",
                actual=Decimal("2.50"),
            ),
        )
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.50"),
                released=Decimal("1.50"),
                available=Decimal("7.50"),
            ),
        )

    def test_settle_rounds_actual_to_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "3")
        hold = ledger.settle("s", "1.335")
        self.assertEqual(hold.actual, Decimal("1.34"))
        self.assertEqual(ledger.snapshot().released, Decimal("1.66"))

    def test_settle_for_full_amount_refunds_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s", "5")
        ledger.settle("s", "5")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("5.00"))
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settle_zero_refunds_whole_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("s", "2")
        ledger.settle("s", "0")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("2.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_release_returns_hold_to_budget(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("s", "6")
        hold = ledger.release("s")
        self.assertEqual(hold.state, "released")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("6.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_step_name_is_stripped(self) -> None:
        ledger = CostLedger("10")
        self.assertEqual(ledger.reserve(" build ", "1").step, "build")
        self.assertEqual(ledger.hold("build").amount, Decimal("1.00"))


class TestOverBudgetRefusal(unittest.TestCase):
    def test_reserve_exactly_cap_is_allowed(self) -> None:
        ledger = CostLedger("3")
        ledger.reserve("a", "1")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_reserve_over_available_is_refused(self) -> None:
        ledger = CostLedger("3")
        ledger.reserve("a", "2.00")
        with self.assertRaises(ValueError):
            ledger.reserve("b", "1.01")
        self.assertNotIn("b", [e.step for e in ledger.audit_log])
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))

    def test_reserve_over_cap_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("1").reserve("a", "1.02")

    def test_refund_frees_budget_for_later_steps(self) -> None:
        ledger = CostLedger("3")
        ledger.reserve("a", "3")
        with self.assertRaises(ValueError):
            ledger.reserve("b", "1")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_over_reservation_is_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(ValueError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.hold("a").state, "reserved")


class TestInvalidInputs(unittest.TestCase):
    def test_negative_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_malformed_amounts_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in (1.0, "x", None, True, "inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("a", bad)

    def test_negative_actual_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.hold("a").state, "reserved")

    def test_empty_step_name_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve(bad, "1")

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.settle("ghost", "1")

    def test_settle_twice_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(ValueError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_release_after_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(ValueError):
            ledger.release("a")

    def test_release_unreserved_step_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(ValueError):
            ledger.release("ghost")

    def test_settle_after_release_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(ValueError):
            ledger.settle("a", "1")

    def test_hold_unknown_step_refused(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("10").hold("nope")


class TestAuditAndReconcile(unittest.TestCase):
    def build(self) -> CostLedger:
        ledger = CostLedger("10.00")
        ledger.reserve("extract", "3.00")
        ledger.reserve("load", "4.00")
        ledger.settle("extract", "2.499")
        ledger.release("load")
        return ledger

    def test_audit_log_is_ordered(self) -> None:
        log = self.build().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual(
            log[2],
            AuditEntry(
                seq=3,
                action="settle",
                step="extract",
                amount=Decimal("3.00"),
                actual=Decimal("2.50"),
                released=Decimal("0.50"),
            ),
        )
        self.assertEqual(log[3].released, Decimal("4.00"))
        self.assertIsNone(log[0].actual)

    def test_snapshot_after_sequence(self) -> None:
        snap = self.build().snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.50"),
                released=Decimal("4.50"),
                available=Decimal("7.50"),
            ),
        )

    def test_reconcile_clean_ledger(self) -> None:
        self.assertEqual(self.build().reconcile(), [])

    def test_reconcile_empty_ledger(self) -> None:
        self.assertEqual(CostLedger("1").reconcile(), [])

    def test_reconcile_with_open_reservations(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.25")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.reconcile(), [])
        self.assertEqual(ledger.snapshot().available, Decimal("6.75"))

    def test_snapshot_is_deterministic(self) -> None:
        self.assertEqual(self.build().snapshot(), self.build().snapshot())


if __name__ == "__main__":
    unittest.main()
