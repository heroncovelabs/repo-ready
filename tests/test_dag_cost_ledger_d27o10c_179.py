import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_179 import (
    CostLedger,
    LedgerError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("2.345")), Decimal("2.35"))
        self.assertEqual(to_cents(7), Decimal("7.00"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (0.1, True, False):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("abc", "-0.01", "NaN", "Infinity", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(to_cents("0"), Decimal("0.00"))


class TestCostLedgerConstruction(unittest.TestCase):
    def test_cap_is_quantized(self) -> None:
        self.assertEqual(CostLedger("10.005").workflow_cap_usd, Decimal("10.01"))

    def test_zero_or_negative_cap_rejected(self) -> None:
        for bad in ("0", "0.004", "-5", "x"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                CostLedger(bad)

    def test_initial_snapshot(self) -> None:
        snap = CostLedger("100").snapshot()
        self.assertEqual(snap.cap, Decimal("100.00"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("100.00"))


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("fetch", "4.00")
        snap = ledger.settle("fetch", "2.75")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("2.75"))
        self.assertEqual(snap.available, Decimal("7.25"))
        last = ledger.audit_log[-1]
        self.assertEqual(last.action, "settle")
        self.assertEqual(last.amount, Decimal("2.75"))
        self.assertEqual(last.released, Decimal("1.25"))

    def test_exact_cent_rounding_on_settlement(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "0.51")
        snap = ledger.settle("a", "0.505")
        self.assertEqual(snap.settled, Decimal("0.51"))
        self.assertEqual(snap.available, Decimal("0.49"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.00"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_zero_settlement_refunds_full_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("3.00"))

    def test_release_frees_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("6.00"))

    def test_step_names_are_stripped(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve(" a ", "1")
        self.assertEqual(ledger.audit_log[0].step, "a")


class TestBudgetAndInvalidTransitions(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_accepted(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        snap = ledger.reserve("b", "3")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_reservation_after_refused_one_still_succeeds(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "9")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2")
        snap = ledger.reserve("c", "1")
        self.assertEqual(snap.reserved, Decimal("10.00"))
        self.assertEqual([e.step for e in ledger.audit_log], ["a", "c"])

    def test_zero_reservation_accepted_and_settled(self) -> None:
        ledger = CostLedger("10")
        snap = ledger.reserve("free", "0")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        snap = ledger.settle("free", "0")
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_over_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))

    def test_duplicate_reservation_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserve_after_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")

    def test_double_settle_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "0")

    def test_release_unreserved_or_twice_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")

    def test_negative_amounts_refused(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.01")

    def test_invalid_step_names_refused(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1")

    def test_rejected_transitions_leave_no_audit_entry(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("nope", "1")
        self.assertEqual(ledger.audit_log, ())


class TestSnapshotAndAuditLog(unittest.TestCase):
    def test_audit_log_is_ordered_and_exact(self) -> None:
        ledger = CostLedger("20")
        ledger.reserve("extract", "5.00")
        ledger.reserve("load", "10.00")
        ledger.settle("extract", "4.10")
        ledger.release("load")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step for e in log], ["extract", "load", "extract", "load"])
        self.assertEqual(log[2].amount, Decimal("4.10"))
        self.assertEqual(log[2].released, Decimal("0.90"))
        self.assertEqual(log[3].released, Decimal("10.00"))

    def test_snapshot_balances_after_mixed_flow(self) -> None:
        ledger = CostLedger("20")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "10.00")
        ledger.settle("a", "4.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("20.00"))
        self.assertEqual(snap.reserved, Decimal("10.00"))
        self.assertEqual(snap.settled, Decimal("4.10"))
        self.assertEqual(snap.available, Decimal("5.90"))

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_deterministic_across_identical_runs(self) -> None:
        def run() -> tuple:
            ledger = CostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "3.33")
            return ledger.snapshot(), ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
