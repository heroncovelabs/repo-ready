import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_080 import (
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    LedgerError,
    StepStateError,
)


def make_ledger() -> CostLedger:
    return CostLedger("wf-1", "10.00")


class TestConstruction(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        snap = make_ledger().balance_snapshot()
        self.assertEqual(
            snap,
            BalanceSnapshot(
                workflow_id="wf-1",
                cap_usd=Decimal("10.00"),
                reserved_usd=Decimal("0.00"),
                settled_usd=Decimal("0.00"),
                available_usd=Decimal("10.00"),
            ),
        )

    def test_cap_is_rounded_to_cent(self) -> None:
        self.assertEqual(CostLedger("w", "2.005").cap_usd, Decimal("2.01"))

    def test_invalid_cap_raises(self) -> None:
        for bad in ("0", "-1", "abc", 1.5, True, "NaN", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CostLedger("w", bad)

    def test_empty_workflow_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            CostLedger("  ", "1.00")


class TestReserveAndSettle(unittest.TestCase):
    def test_exact_cent_rounding_on_reserve(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "3.333")
        snap = ledger.reserve("s2", "2.005")
        self.assertEqual(snap.reserved_usd, Decimal("5.34"))
        self.assertEqual(snap.available_usd, Decimal("4.66"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "3.333")  # holds 3.33
        ledger.reserve("s2", "2.005")  # holds 2.01
        snap = ledger.settle("s1", "2.10")
        self.assertEqual(snap.reserved_usd, Decimal("2.01"))
        self.assertEqual(snap.settled_usd, Decimal("2.10"))
        self.assertEqual(snap.available_usd, Decimal("5.89"))
        self.assertEqual(ledger.released_usd, Decimal("1.23"))

    def test_settle_rounds_half_up(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "1.00")
        snap = ledger.settle("s1", "0.005")
        self.assertEqual(snap.settled_usd, Decimal("0.01"))
        self.assertEqual(snap.available_usd, Decimal("9.99"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", 4)
        snap = ledger.settle("s1", 4)
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log()], ["reserve", "settle"])

    def test_zero_settlement_releases_full_hold(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "2.50")
        snap = ledger.settle("s1", "0")
        self.assertEqual(snap.settled_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))
        self.assertEqual(ledger.released_usd, Decimal("2.50"))

    def test_zero_reservation_allowed(self) -> None:
        ledger = make_ledger()
        snap = ledger.reserve("s1", "0")
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))


class TestRefusals(unittest.TestCase):
    def test_over_budget_reservation_refused(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "9.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("s2", "1.01")
        self.assertEqual(ledger.balance_snapshot().available_usd, Decimal("1.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reservation_exactly_available_allowed(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "9.00")
        self.assertEqual(ledger.reserve("s2", "1.00").available_usd, Decimal("0.00"))

    def test_settle_above_hold_refused(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("s1", "1.01")
        self.assertEqual(ledger.balance_snapshot().reserved_usd, Decimal("1.00"))

    def test_negative_amounts_refused(self) -> None:
        ledger = make_ledger()
        with self.assertRaises(ValueError):
            ledger.reserve("s1", "-0.01")
        ledger.reserve("s1", "1.00")
        with self.assertRaises(ValueError):
            ledger.settle("s1", "-1")

    def test_malformed_amounts_refused(self) -> None:
        ledger = make_ledger()
        for bad in (1.5, None, "abc", "NaN", "Infinity", True, ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.reserve("s1", bad)
        self.assertEqual(ledger.audit_log(), ())

    def test_empty_step_id_refused(self) -> None:
        with self.assertRaises(ValueError):
            make_ledger().reserve("", "1.00")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_refused(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "1.00")
        with self.assertRaises(StepStateError):
            ledger.reserve("s1", "0.50")
        self.assertEqual(ledger.balance_snapshot().reserved_usd, Decimal("1.00"))

    def test_settle_unreserved_step_refused(self) -> None:
        with self.assertRaises(StepStateError):
            make_ledger().settle("ghost", "1.00")

    def test_double_settle_refused(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "2.00")
        ledger.settle("s1", "1.00")
        with self.assertRaises(StepStateError):
            ledger.settle("s1", "1.00")
        self.assertEqual(ledger.balance_snapshot().settled_usd, Decimal("1.00"))

    def test_reserve_after_settle_refused(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "2.00")
        ledger.settle("s1", "1.00")
        with self.assertRaises(StepStateError):
            ledger.reserve("s1", "1.00")

    def test_errors_are_ledger_errors(self) -> None:
        self.assertTrue(issubclass(StepStateError, LedgerError))
        self.assertTrue(issubclass(BudgetExceededError, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))


class TestAuditAndReconcile(unittest.TestCase):
    def test_ordered_audit_log(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "3.00")
        ledger.reserve("s2", "2.00")
        ledger.settle("s1", "1.25")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount_usd) for e in log],
            [
                ("reserve", "s1", Decimal("3.00")),
                ("reserve", "s2", Decimal("2.00")),
                ("settle", "s1", Decimal("1.25")),
                ("release", "s1", Decimal("1.75")),
            ],
        )

    def test_refused_operations_leave_no_audit_entry(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "1.00")
        with self.assertRaises(StepStateError):
            ledger.reserve("s1", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("s2", "100")
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_reconcile_matches_live_state(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "3.00")
        ledger.reserve("s2", "2.00")
        ledger.settle("s1", "1.25")
        self.assertEqual(ledger.reconcile(), ledger.balance_snapshot())

    def test_snapshot_to_dict_is_fixed_point(self) -> None:
        ledger = make_ledger()
        ledger.reserve("s1", "0.10")
        self.assertEqual(
            ledger.balance_snapshot().to_dict(),
            {
                "workflow_id": "wf-1",
                "cap_usd": "10.00",
                "reserved_usd": "0.10",
                "settled_usd": "0.00",
                "available_usd": "9.90",
            },
        )


if __name__ == "__main__":
    unittest.main()
