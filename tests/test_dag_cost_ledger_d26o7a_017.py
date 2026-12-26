import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_017 import (
    AuditEntry,
    BalanceSnapshot,
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def assert_reconciled(test: unittest.TestCase, ledger: WorkflowCostLedger) -> None:
    report = ledger.reconcile()
    test.assertTrue(
        report.balanced,
        f"holds+excess={report.holds + report.excess} != "
        f"settled+released+on_hold={report.settled + report.released + report.on_hold}",
    )


class TestSnapshotAndCents(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("100")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("100.00"),
            ),
        )

    def test_hold_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        snap = ledger.reserve("a", "1.005")
        self.assertEqual(snap.reserved, Decimal("1.01"))
        snap = ledger.reserve("b", "1.004")
        self.assertEqual(snap.reserved, Decimal("2.01"))
        assert_reconciled(self, ledger)

    def test_settle_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.00")
        snap = ledger.settle("a", "1.125")
        self.assertEqual(snap.settled, Decimal("1.13"))
        self.assertEqual(snap.available, Decimal("8.87"))
        assert_reconciled(self, ledger)

    def test_cap_rounds_half_up(self) -> None:
        self.assertEqual(WorkflowCostLedger("0.125").snapshot().cap, Decimal("0.13"))

    def test_int_and_decimal_inputs_accepted(self) -> None:
        ledger = WorkflowCostLedger(Decimal("50"))
        ledger.reserve("a", 20)
        self.assertEqual(ledger.snapshot().available, Decimal("30.00"))

    def test_float_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))

    def test_bool_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(ValueError):
            ledger.reserve("a", "NaN")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "Infinity")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "not-a-number")

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> list[BalanceSnapshot]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "3.333")
            ledger.reserve("b", "2.00")
            ledger.settle("a", "1.00")
            ledger.release("b")
            return [ledger.snapshot()]

        self.assertEqual(run(), run())


class TestNegativeAndInvalidInput(unittest.TestCase):
    def test_negative_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log, ())

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")

    def test_negative_actual_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(ValueError):
            ledger.settle("a", "-1")
        # Hold is still open after the refused settlement.
        self.assertTrue(ledger.reconcile().balanced)
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))

    def test_zero_hold_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0")
        ledger.settle("a", "0")
        assert_reconciled(self, ledger)

    def test_blank_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(ValueError):
            ledger.reserve("  ", "1")


class TestOverBudgetRefusal(unittest.TestCase):
    def test_hold_exceeding_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("4.00"))
        assert_reconciled(self, ledger)

    def test_hold_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        snap = ledger.reserve("a", "10.00")
        self.assertEqual(snap.available, Decimal("0.00"))
        assert_reconciled(self, ledger)

    def test_hold_refused_when_settled_spend_consumes_budget(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "5.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "5.01")
        ledger.reserve("b", "5.00")
        assert_reconciled(self, ledger)

    def test_charge_below_hold_never_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "0.01")
        self.assertEqual(ledger.snapshot().available, Decimal("9.99"))
        assert_reconciled(self, ledger)

    def test_charge_above_hold_accepted_when_free_budget_covers_excess(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "2.00")
        # Free budget once a's hold is removed: 10 - 2 = 8.00. Charge 5.50 is
        # 1.50 above its 4.00 hold, so it is accepted and the excess is counted.
        snap = ledger.settle("a", "5.50")
        self.assertEqual(snap.settled, Decimal("5.50"))
        self.assertEqual(snap.reserved, Decimal("2.00"))
        self.assertEqual(snap.available, Decimal("2.50"))
        report = ledger.reconcile()
        self.assertEqual(report.excess, Decimal("1.50"))
        assert_reconciled(self, ledger)

    def test_charge_above_hold_refused_when_free_budget_short(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        # Free budget once a's hold is removed: 10 - 5 = 5.00. Charge 5.01 exceeds it.
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "5.01")
        # Nothing changed.
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("9.00"))
        self.assertEqual(ledger.reconcile().excess, Decimal("0.00"))
        self.assertIn("a", {e.step_id for e in ledger.audit_log if e.action == "reserve"})
        self.assertFalse(any(e.action == "settle" for e in ledger.audit_log))
        assert_reconciled(self, ledger)

    def test_charge_above_hold_exactly_at_free_budget_accepted(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "5.00")
        snap = ledger.settle("a", "5.00")
        self.assertEqual(snap.available, Decimal("0.00"))
        assert_reconciled(self, ledger)


class TestSettlementAndRefunds(unittest.TestCase):
    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        snap = ledger.settle("a", "3.00")
        self.assertEqual(snap.settled, Decimal("3.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("0.00"))
        self.assertEqual(ledger.reconcile().excess, Decimal("0.00"))
        assert_reconciled(self, ledger)

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        snap = ledger.settle("a", "1.25")
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("8.75"))
        self.assertEqual(ledger.reconcile().released, Decimal("1.75"))
        assert_reconciled(self, ledger)

    def test_partial_refund_frees_budget_for_other_steps(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "3.00")
        ledger.settle("a", "2.00")
        ledger.reserve("b", "3.00")
        assert_reconciled(self, ledger)

    def test_full_release_refunds_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.reconcile().released, Decimal("4.00"))
        assert_reconciled(self, ledger)

    def test_zero_charge_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.settle("a", "0")
        self.assertEqual(ledger.reconcile().released, Decimal("4.00"))
        assert_reconciled(self, ledger)

    def test_still_open_hold_reconciles(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        ledger.reserve("b", "1.00")
        ledger.settle("b", "0.40")
        report = ledger.reconcile()
        self.assertEqual(report.on_hold, Decimal("4.00"))
        self.assertEqual(report.holds, Decimal("5.00"))
        assert_reconciled(self, ledger)


class TestReconciliationEveryStep(unittest.TestCase):
    def test_reconciles_after_every_kind_of_step(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        assert_reconciled(self, ledger)
        ledger.reserve("below", "10.00")
        assert_reconciled(self, ledger)
        ledger.reserve("exact", "10.00")
        assert_reconciled(self, ledger)
        ledger.reserve("above", "10.00")
        assert_reconciled(self, ledger)
        ledger.reserve("released", "10.00")
        assert_reconciled(self, ledger)
        ledger.reserve("open", "10.00")
        assert_reconciled(self, ledger)

        ledger.settle("below", "4.00")
        assert_reconciled(self, ledger)
        ledger.settle("exact", "10.00")
        assert_reconciled(self, ledger)
        ledger.settle("above", "12.50")
        assert_reconciled(self, ledger)
        ledger.release("released")
        assert_reconciled(self, ledger)

        report = ledger.reconcile()
        self.assertEqual(report.holds, Decimal("50.00"))
        self.assertEqual(report.excess, Decimal("2.50"))
        self.assertEqual(report.settled, Decimal("26.50"))
        self.assertEqual(report.released, Decimal("16.00"))
        self.assertEqual(report.on_hold, Decimal("10.00"))
        self.assertEqual(report.holds + report.excess, Decimal("52.50"))
        self.assertEqual(report.settled + report.released + report.on_hold, Decimal("52.50"))

    def test_reconciles_when_refusal_happens_midway(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        assert_reconciled(self, ledger)
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "5.00")
        assert_reconciled(self, ledger)
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "11.00")
        assert_reconciled(self, ledger)
        ledger.settle("a", "9.00")
        assert_reconciled(self, ledger)


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        assert_reconciled(self, ledger)

    def test_duplicate_reservation_after_settlement_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")

    def test_duplicate_reservation_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.release("a")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")

    def test_settle_unreserved_step_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1.00")
        self.assertEqual(ledger.audit_log, ())

    def test_double_settle_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1.00")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))
        assert_reconciled(self, ledger)

    def test_settle_after_release_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1.00")
        assert_reconciled(self, ledger)

    def test_release_unreserved_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")

    def test_release_twice_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        ledger.release("a")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")
        assert_reconciled(self, ledger)

    def test_all_refusals_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(OverBudgetError, LedgerError))
        self.assertTrue(issubclass(DuplicateReservationError, LedgerError))
        self.assertTrue(issubclass(UnreservedStepError, LedgerError))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_only_successes_logged(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1.00")
        ledger.reserve("b", "3.00")
        ledger.settle("a", "5.00")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2], AuditEntry(
            sequence=3,
            action="settle",
            step_id="a",
            amount=Decimal("5.00"),
            released=Decimal("0.00"),
            excess=Decimal("1.00"),
        ))
        self.assertEqual(log[3].released, Decimal("3.00"))

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        ledger.reserve("b", "1.00")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log), 2)


if __name__ == "__main__":
    unittest.main()
