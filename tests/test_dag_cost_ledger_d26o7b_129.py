import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_129 import (
    AuditEntry,
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
)


def ledger(cap: object = "100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger(workflow_cap_usd=cap)


class TestRounding(unittest.TestCase):
    def test_cap_and_amounts_round_half_up_to_cents(self) -> None:
        led = ledger("10.005")
        self.assertEqual(led.workflow_cap_usd, Decimal("10.01"))
        self.assertEqual(led.reserve("a", "0.004"), Decimal("0.00"))
        self.assertEqual(led.reserve("b", "1.005"), Decimal("1.01"))
        self.assertEqual(led.reserve("c", 2), Decimal("2.00"))
        self.assertEqual(led.reserve("d", Decimal("0.125")), Decimal("0.13"))

    def test_settle_rounds_charge_to_cents(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        self.assertEqual(led.settle("a", "2.675"), Decimal("2.32"))
        snap = led.snapshot()
        self.assertEqual(snap.settled, Decimal("2.68"))
        self.assertEqual(snap.available, Decimal("7.32"))

    def test_floats_are_rejected(self) -> None:
        led = ledger()
        with self.assertRaises(TypeError):
            led.reserve("a", 1.5)
        with self.assertRaises(TypeError):
            ledger(1.0)
        with self.assertRaises(TypeError):
            led.reserve("a", True)

    def test_non_finite_and_malformed_amounts_rejected(self) -> None:
        led = ledger()
        for bad in ("NaN", "Infinity", "abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                led.reserve("a", bad)


class TestNegativeAndInvalidInput(unittest.TestCase):
    def test_negative_reserve_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ledger().reserve("a", "-0.01")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ledger("-1")

    def test_negative_charge_rejected(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        with self.assertRaises(ValueError):
            led.settle("a", "-1")
        self.assertEqual(led.snapshot().reserved, Decimal("5.00"))

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ledger().reserve("  ", "1")

    def test_zero_amounts_are_allowed(self) -> None:
        led = ledger()
        led.reserve("a", "0")
        self.assertEqual(led.settle("a", "0"), Decimal("0.00"))
        self.assertTrue(led.reconcile().balanced)


class TestOverBudget(unittest.TestCase):
    def test_reserve_past_cap_refused_and_state_unchanged(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            led.reserve("b", "4.01")
        self.assertEqual(led.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(led.audit_log), 1)

    def test_reserve_exactly_to_cap_allowed(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "6.00")
        led.reserve("b", "4.00")
        self.assertEqual(led.snapshot().available, Decimal("0.00"))

    def test_excess_beyond_free_budget_refused_and_state_unchanged(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        led.reserve("b", "4.00")  # free budget is now 1.00
        with self.assertRaises(OverBudgetError):
            led.settle("a", "6.01")  # excess 1.01 > 1.00 free
        self.assertEqual(led.snapshot().settled, Decimal("0.00"))
        self.assertEqual(led.snapshot().reserved, Decimal("9.00"))
        self.assertTrue(led.reconcile().balanced)

    def test_excess_within_free_budget_accepted(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        led.reserve("b", "4.00")  # free budget 1.00
        self.assertEqual(led.settle("a", "6.00"), Decimal("0.00"))
        snap = led.snapshot()
        self.assertEqual(snap.settled, Decimal("6.00"))
        self.assertEqual(snap.reserved, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("0.00"))


class TestPartialRefunds(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        led = ledger("100.00")
        led.reserve("a", "10.00")
        self.assertEqual(led.settle("a", "3.25"), Decimal("6.75"))
        snap = led.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("3.25"))
        self.assertEqual(snap.available, Decimal("96.75"))
        self.assertTrue(led.reconcile().balanced)

    def test_refund_returns_budget_to_other_steps(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "8.00")
        led.settle("a", "1.00")
        self.assertEqual(led.reserve("b", "9.00"), Decimal("9.00"))

    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.settle("a", "4.00"), Decimal("0.00"))
        snap = led.snapshot()
        self.assertEqual(snap.settled, Decimal("4.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertTrue(led.reconcile().balanced)

    def test_full_release_of_open_step(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "4.00")
        self.assertEqual(led.release("a"), Decimal("4.00"))
        self.assertEqual(led.snapshot().available, Decimal("10.00"))
        self.assertTrue(led.reconcile().balanced)


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")
        self.assertEqual(led.snapshot().reserved, Decimal("1.00"))

    def test_duplicate_reservation_rejected_after_settlement(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            led.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        led = ledger()
        with self.assertRaises(InvalidTransitionError):
            led.settle("ghost", "1")
        self.assertEqual(led.audit_log, ())

    def test_settling_twice_rejected(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.settle("a", "2")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1")
        self.assertEqual(led.snapshot().settled, Decimal("2.00"))

    def test_settle_after_release_rejected(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.release("a")
        with self.assertRaises(InvalidTransitionError):
            led.settle("a", "1")

    def test_release_after_settle_rejected(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            led.release("a")

    def test_release_unknown_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            ledger().release("ghost")


class TestSnapshot(unittest.TestCase):
    def test_snapshot_fields_and_determinism(self) -> None:
        led = ledger("50.00")
        led.reserve("a", "20.00")
        led.reserve("b", "10.00")
        led.settle("a", "12.50")
        first = led.snapshot()
        self.assertEqual(
            first,
            BalanceSnapshot(
                cap=Decimal("50.00"),
                reserved=Decimal("10.00"),
                settled=Decimal("12.50"),
                available=Decimal("27.50"),
            ),
        )
        self.assertEqual(led.snapshot(), first)

    def test_identical_histories_produce_identical_logs(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            led = ledger("20.00")
            led.reserve("a", "5")
            led.reserve("b", "5")
            led.settle("a", "6")
            led.release("b")
            return led.audit_log

        self.assertEqual(run(), run())

    def test_snapshot_is_zero_for_empty_ledger(self) -> None:
        snap = ledger("7.00").snapshot()
        self.assertEqual(
            (snap.cap, snap.reserved, snap.settled, snap.available),
            (Decimal("7.00"), Decimal("0.00"), Decimal("0.00"), Decimal("7.00")),
        )


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_complete(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "4")
        led.reserve("b", "3")
        led.settle("a", "2.50")
        led.settle("b", "4")
        log = led.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([(e.event, e.step_id) for e in log], [
            ("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("settle", "b"),
        ])
        self.assertEqual(log[2], AuditEntry(
            sequence=3, event="settle", step_id="a", amount=Decimal("2.50"),
            excess=Decimal("0.00"), released=Decimal("1.50"),
        ))
        self.assertEqual(log[3].excess, Decimal("1.00"))

    def test_rejected_operations_are_not_logged(self) -> None:
        led = ledger("5.00")
        led.reserve("a", "5")
        for op in (
            lambda: led.reserve("b", "1"),
            lambda: led.reserve("a", "1"),
            lambda: led.settle("ghost", "1"),
        ):
            with self.assertRaises(LedgerError):
                op()
        self.assertEqual(len(led.audit_log), 1)

    def test_audit_log_is_immutable_view(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        with self.assertRaises(AttributeError):
            led.audit_log.append(None)  # type: ignore[attr-defined]


class TestReconciliation(unittest.TestCase):
    def test_reconciles_after_charge_below_hold(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        led.settle("a", "3.00")
        report = led.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.holds, Decimal("5.00"))
        self.assertEqual(report.excess, Decimal("0.00"))
        self.assertEqual(report.settled, Decimal("3.00"))
        self.assertEqual(report.released, Decimal("2.00"))
        self.assertEqual(report.on_hold, Decimal("0.00"))

    def test_reconciles_after_charge_exactly_at_hold(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        led.settle("a", "5.00")
        report = led.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.settled, Decimal("5.00"))
        self.assertEqual(report.released, Decimal("0.00"))

    def test_reconciles_after_charge_above_hold(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        led.reserve("b", "2.00")
        led.settle("a", "6.50")  # excess 1.50 from free budget (3.00 free)
        report = led.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.holds, Decimal("7.00"))
        self.assertEqual(report.excess, Decimal("1.50"))
        self.assertEqual(report.settled, Decimal("6.50"))
        self.assertEqual(report.released, Decimal("0.00"))
        self.assertEqual(report.on_hold, Decimal("2.00"))
        self.assertEqual(report.holds + report.excess,
                         report.settled + report.released + report.on_hold)

    def test_reconciles_after_release(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        led.release("a")
        report = led.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.released, Decimal("5.00"))
        self.assertEqual(report.settled, Decimal("0.00"))

    def test_reconciles_with_step_still_open(self) -> None:
        led = ledger("10.00")
        led.reserve("a", "5.00")
        report = led.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.on_hold, Decimal("5.00"))
        self.assertEqual(report.holds, Decimal("5.00"))

    def test_reconciles_mixed_workflow(self) -> None:
        led = ledger("100.00")
        led.reserve("below", "10.00")
        led.reserve("exact", "20.00")
        led.reserve("above", "15.00")
        led.reserve("cancelled", "7.00")
        led.reserve("open", "8.25")
        led.settle("below", "9.99")
        led.settle("exact", "20.00")
        led.settle("above", "16.10")
        led.release("cancelled")
        report = led.reconcile()
        self.assertTrue(report.balanced)
        self.assertEqual(report.holds, Decimal("60.25"))
        self.assertEqual(report.excess, Decimal("1.10"))
        self.assertEqual(report.settled, Decimal("46.09"))
        self.assertEqual(report.released, Decimal("0.01") + Decimal("7.00"))
        self.assertEqual(report.on_hold, Decimal("8.25"))
        snap = led.snapshot()
        self.assertEqual(snap.available, Decimal("100.00") - Decimal("8.25") - Decimal("46.09"))


if __name__ == "__main__":
    unittest.main()
