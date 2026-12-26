import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_180 import (
    BalanceSnapshot,
    CostLedger,
    DuplicateStepError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))

    def test_int_and_str_inputs(self) -> None:
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents("0"), Decimal("0.00"))
        self.assertEqual(to_cents(" 7.5 "), Decimal("7.50"))

    def test_rejects_float_and_bool(self) -> None:
        for bad in (0.1, True, None, ["1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                to_cents(bad)

    def test_rejects_malformed_negative_and_non_finite(self) -> None:
        for bad in ("", "abc", "-0.01", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            to_cents("-1")


class TestCostLedgerBasics(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("10")
        snap = ledger.snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(
            snap.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "0.00", "available": "10.00"},
        )
        self.assertEqual(ledger.audit_log, ())

    def test_invalid_cap_rejected(self) -> None:
        for bad in ("-1", "x", 2.5):
            with self.subTest(bad=bad), self.assertRaises((LedgerError, TypeError)):
                CostLedger(bad)

    def test_reserve_then_settle_full_charge(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("build", "4.00"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("6.00"))
        self.assertEqual(ledger.settle("build", "4.00"), Decimal("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("6.00"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("test", "3.00")
        remainder = ledger.settle("test", "1.25")
        self.assertEqual(remainder, Decimal("1.75"))
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.25"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("8.75"))
        self.assertEqual(ledger.released, Decimal("1.75"))

    def test_settle_zero_refunds_whole_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("lint", "2")
        self.assertEqual(ledger.settle("lint", "0"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))

    def test_cent_rounding_on_settlement(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "0.335")
        self.assertEqual(ledger.reserved, Decimal("0.34"))
        remainder = ledger.settle("a", "0.334")
        self.assertEqual(remainder, Decimal("0.01"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.33"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.67"))

    def test_settle_equal_to_hold_exact_boundary(self) -> None:
        ledger = CostLedger("2.00")
        ledger.reserve("a", "2.00")
        self.assertEqual(ledger.settle("a", "2.00"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_hold(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("deploy", "3.50")
        self.assertEqual(ledger.release("deploy"), Decimal("3.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.released, Decimal("3.50"))


class TestCostLedgerRules(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("4.00"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_refused_and_hold_kept(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("0.00"))
        self.assertEqual(ledger.settle("a", "2.00"), Decimal("0.00"))

    def test_negative_amounts_rejected(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve("a", "0.50")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_duplicate_detection_ignores_surrounding_space(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(DuplicateStepError):
            ledger.reserve(" a ", "1.00")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("ghost", "1.00")

    def test_settle_twice_rejected(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "0.00")
        with self.assertRaises(UnreservedStepError):
            ledger.release("a")

    def test_release_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10.00")
        with self.assertRaises(UnreservedStepError):
            ledger.release("ghost")

    def test_empty_and_non_string_step_ids_rejected(self) -> None:
        ledger = CostLedger("10.00")
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve(bad, "1.00")
        with self.assertRaises(TypeError):
            ledger.reserve(7, "1.00")  # type: ignore[arg-type]

    def test_rejected_operations_leave_log_unchanged(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "1.00")
        before = ledger.audit_log
        for call in (
            lambda: ledger.reserve("a", "0.10"),
            lambda: ledger.reserve("b", "0.10"),
            lambda: ledger.settle("zzz", "0.10"),
            lambda: ledger.settle("a", "1.01"),
        ):
            with self.assertRaises(LedgerError):
                call()
        self.assertEqual(ledger.audit_log, before)


class TestAuditAndReconciliation(unittest.TestCase):
    def test_ordered_audit_log(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("fetch", "2.00")
        ledger.reserve("build", "3.00")
        ledger.settle("fetch", "1.50")
        ledger.release("build")
        log = [(e.seq, e.action, e.step_id, e.amount) for e in ledger.audit_log]
        self.assertEqual(
            log,
            [
                (1, "reserve", "fetch", Decimal("2.00")),
                (2, "reserve", "build", Decimal("3.00")),
                (3, "settle", "fetch", Decimal("1.50")),
                (4, "refund", "fetch", Decimal("0.50")),
                (5, "release", "build", Decimal("3.00")),
            ],
        )

    def test_no_refund_entry_when_fully_charged(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_reconciliation_balances(self) -> None:
        ledger = CostLedger("20.00")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "7.25")
        ledger.reserve("c", "4.10")
        ledger.settle("a", "4.99")
        ledger.release("c")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("4.99"))
        self.assertEqual(snap.reserved, Decimal("7.25"))
        self.assertEqual(snap.available, Decimal("7.76"))
        self.assertEqual(snap.cap, snap.reserved + snap.settled + snap.available)
        self.assertEqual(ledger.released, Decimal("4.11"))

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = CostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.111")
            return ledger.snapshot().as_dict()

        self.assertEqual(run(), run())
        self.assertEqual(run()["available"], "8.88")


if __name__ == "__main__":
    unittest.main()
