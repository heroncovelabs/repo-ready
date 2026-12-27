import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_105 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def ledger(cap: object = "100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger("wf-1", cap)


class TestBalances(unittest.TestCase):
    def test_snapshot_fields_and_types(self) -> None:
        led = ledger("50")
        led.reserve("a", "10.5")
        snap = led.snapshot()
        self.assertEqual(snap, BalanceSnapshot(
            cap=Decimal("50.00"), reserved=Decimal("10.50"),
            settled=Decimal("0.00"), available=Decimal("39.50"),
        ))
        for value in (snap.cap, snap.reserved, snap.settled, snap.available):
            self.assertIsInstance(value, Decimal)

    def test_snapshot_is_deterministic(self) -> None:
        a, b = ledger(), ledger()
        for led in (a, b):
            led.reserve("s1", "3.333")
            led.settle("s1", "1.11")
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.audit_log, b.audit_log)


class TestRounding(unittest.TestCase):
    def test_half_up_to_cents_on_reserve(self) -> None:
        led = ledger()
        self.assertEqual(led.reserve("a", "0.005"), Decimal("0.01"))
        self.assertEqual(led.reserve("b", "0.004"), Decimal("0.00"))
        self.assertEqual(led.reserve("c", "1.015"), Decimal("1.02"))

    def test_half_up_to_cents_on_settle(self) -> None:
        led = ledger()
        led.reserve("a", "10.00")
        refund = led.settle("a", "3.335")  # 3.34 charged, 6.66 released
        self.assertEqual(refund, Decimal("6.66"))
        self.assertEqual(led.snapshot().settled, Decimal("3.34"))

    def test_int_and_decimal_inputs_exact(self) -> None:
        led = ledger(10)
        led.reserve("a", Decimal("0.1"))
        led.reserve("b", 2)
        self.assertEqual(led.snapshot().reserved, Decimal("2.10"))

    def test_float_rejected(self) -> None:
        led = ledger()
        with self.assertRaises(TypeError):
            led.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger(1.0)

    def test_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ledger().reserve("a", True)

    def test_non_numeric_string_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "NaN")


class TestReconciliationEveryStep(unittest.TestCase):
    def assertBalanced(self, led: WorkflowCostLedger) -> None:
        rec = led.reconcile()
        self.assertTrue(rec.balanced)
        self.assertEqual(rec.total_holds, rec.settled + rec.released + rec.reserved)

    def test_reconciles_after_each_step_kind(self) -> None:
        led = ledger("100")
        self.assertBalanced(led)
        led.reserve("below", "10.00")
        self.assertBalanced(led)
        led.settle("below", "4.00")          # charged below hold
        self.assertBalanced(led)
        led.reserve("exact", "5.00")
        self.assertBalanced(led)
        led.settle("exact", "5.00")          # charged exactly at hold
        self.assertBalanced(led)
        led.reserve("released", "7.00")
        self.assertBalanced(led)
        led.release("released")              # released without charge
        self.assertBalanced(led)
        led.reserve("open", "20.00")
        self.assertBalanced(led)             # still open
        rec = led.reconcile()
        self.assertEqual(rec.settled, Decimal("9.00"))
        self.assertEqual(rec.released, Decimal("13.00"))
        self.assertEqual(rec.reserved, Decimal("20.00"))

    def test_charge_above_hold_refused_and_ledger_still_balances(self) -> None:
        led = ledger("100")
        led.reserve("a", "10.00")
        with self.assertRaises(LedgerError):
            led.settle("a", "10.01")
        self.assertEqual(led.step_state("a"), "reserved")
        self.assertBalanced(led)
        self.assertEqual(led.snapshot().settled, Decimal("0.00"))


class TestPartialRefunds(unittest.TestCase):
    def test_settle_returns_remainder(self) -> None:
        led = ledger()
        led.reserve("a", "12.34")
        self.assertEqual(led.settle("a", "2.34"), Decimal("10.00"))
        snap = led.snapshot()
        self.assertEqual((snap.reserved, snap.settled, snap.available),
                         (Decimal("0.00"), Decimal("2.34"), Decimal("97.66")))

    def test_settle_zero_refunds_full_hold(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        self.assertEqual(led.settle("a", "0"), Decimal("5.00"))
        self.assertEqual(led.snapshot().available, Decimal("100.00"))

    def test_settle_exact_refunds_nothing(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        self.assertEqual(led.settle("a", "5"), Decimal("0.00"))

    def test_released_refund_is_recorded_in_audit(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.settle("a", "1")
        self.assertEqual(led.audit_log[-1].released, Decimal("4.00"))


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        led = ledger("10")
        led.reserve("a", "6")
        with self.assertRaises(LedgerError):
            led.reserve("b", "4.01")
        self.assertIsNone(led.step_state("b"))
        self.assertEqual(led.snapshot().available, Decimal("4.00"))

    def test_exact_cap_allowed(self) -> None:
        led = ledger("10")
        led.reserve("a", "6")
        led.reserve("b", "4")
        self.assertEqual(led.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        led = ledger("10")
        led.reserve("a", "10")
        led.settle("a", "9")  # 1.00 refunded
        with self.assertRaises(LedgerError):
            led.reserve("b", "1.01")
        led.reserve("b", "1")
        self.assertTrue(led.reconcile().balanced)

    def test_refund_frees_budget_for_new_step(self) -> None:
        led = ledger("10")
        led.reserve("a", "10")
        led.settle("a", "1")
        led.reserve("b", "9")
        self.assertEqual(led.snapshot().available, Decimal("0.00"))

    def test_zero_cap_refuses_any_positive_hold(self) -> None:
        led = ledger("0")
        with self.assertRaises(LedgerError):
            led.reserve("a", "0.01")

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger("-1")


class TestInvalidInputs(unittest.TestCase):
    def test_negative_reserve_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("a", "-0.01")

    def test_negative_charge_rejected(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        with self.assertRaises(LedgerError):
            led.settle("a", "-1")
        self.assertEqual(led.step_state("a"), "reserved")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().reserve("", "1")
        with self.assertRaises(LedgerError):
            ledger().reserve(None, "1")  # type: ignore[arg-type]

    def test_failed_reserve_leaves_no_trace(self) -> None:
        led = ledger("1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "-1")
        self.assertEqual(led.audit_log, ())
        self.assertEqual(led.reconcile().total_holds, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")

    def test_reserve_after_settle_refused(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")

    def test_reserve_after_release_refused(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        led.release("a")
        with self.assertRaises(LedgerError):
            led.reserve("a", "1")

    def test_settle_unreserved_refused(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().settle("ghost", "1")

    def test_settle_twice_refused(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.settle("a", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")
        self.assertEqual(led.snapshot().settled, Decimal("1.00"))

    def test_settle_after_release_refused(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.release("a")
        with self.assertRaises(LedgerError):
            led.settle("a", "1")

    def test_release_unreserved_refused(self) -> None:
        with self.assertRaises(LedgerError):
            ledger().release("ghost")

    def test_release_twice_refused(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.release("a")
        with self.assertRaises(LedgerError):
            led.release("a")

    def test_release_after_settle_refused(self) -> None:
        led = ledger()
        led.reserve("a", "5")
        led.settle("a", "5")
        with self.assertRaises(LedgerError):
            led.release("a")


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_with_snapshots(self) -> None:
        led = ledger("100")
        led.reserve("a", "10")
        led.reserve("b", "20")
        led.settle("a", "4")
        led.release("b")
        log = led.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[2].amount, Decimal("4.00"))
        self.assertEqual(log[2].released, Decimal("6.00"))
        self.assertEqual(log[3].released, Decimal("20.00"))
        self.assertEqual(log[3].balance.available, Decimal("96.00"))

    def test_audit_log_is_read_only_copy(self) -> None:
        led = ledger()
        led.reserve("a", "1")
        self.assertIsInstance(led.audit_log, tuple)

    def test_refused_operations_not_logged(self) -> None:
        led = ledger("5")
        led.reserve("a", "5")
        with self.assertRaises(LedgerError):
            led.reserve("b", "1")
        with self.assertRaises(LedgerError):
            led.settle("a", "6")
        self.assertEqual(len(led.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
