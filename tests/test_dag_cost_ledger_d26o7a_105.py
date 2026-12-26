import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_105 import (
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    to_cents,
)


def assert_balanced(test: unittest.TestCase, ledger: CostLedger) -> None:
    rec = ledger.reconcile()
    test.assertTrue(rec.balanced, f"unbalanced: difference={rec.difference}")
    test.assertEqual(
        rec.holds_total + rec.excess_total,
        rec.settled_total + rec.released_total + rec.open_holds,
    )


class TestBalances(unittest.TestCase):
    def test_snapshot_tracks_cap_reserved_settled_available(self) -> None:
        ledger = CostLedger("100.00")
        ledger.reserve("a", "40.00")
        snap = ledger.snapshot()
        self.assertEqual(snap, BalanceSnapshot(
            cap=Decimal("100.00"), reserved=Decimal("40.00"),
            settled=Decimal("0.00"), available=Decimal("60.00"),
        ))
        ledger.settle("a", "30.00")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("30.00"))
        self.assertEqual(snap.available, Decimal("70.00"))
        self.assertEqual(snap.as_dict(), {
            "cap": "100.00", "reserved": "0.00",
            "settled": "30.00", "available": "70.00",
        })

    def test_snapshot_is_deterministic_for_same_history(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = CostLedger(50)
            ledger.reserve("a", "10")
            ledger.reserve("b", "5.5")
            ledger.settle("a", "7")
            ledger.release("b")
            return [entry.snapshot.as_dict() for entry in ledger.audit_log()]

        self.assertEqual(run(), run())

    def test_audit_log_is_ordered_with_sequence_numbers(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "4")
        ledger.release("b")
        log = ledger.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle", "release"])
        self.assertEqual([e.step_id for e in log], ["a", "b", "a", "b"])
        self.assertEqual(log[2].released, Decimal("6.00"))
        self.assertEqual(log[2].snapshot.settled, Decimal("4.00"))

    def test_audit_log_returns_copy(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        log = ledger.audit_log()
        self.assertIsInstance(log, tuple)
        self.assertEqual(len(ledger.audit_log()), 1)


class TestCentRounding(unittest.TestCase):
    def test_to_cents_rounds_half_up(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("2.345"), Decimal("2.35"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_reserve_stores_rounded_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "0.125")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.13"))

    def test_decimal_sums_are_exact(self) -> None:
        ledger = CostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        assert_balanced(self, ledger)

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger(0.1)
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "nan")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")


class TestPartialRefunds(unittest.TestCase):
    def test_charge_below_hold_releases_remainder(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10.00")
        entry = ledger.settle("a", "3.25")
        self.assertEqual(entry.released, Decimal("6.75"))
        self.assertEqual(entry.excess, Decimal("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("3.25"))
        self.assertEqual(snap.available, Decimal("96.75"))
        self.assertEqual(ledger.step_state("a"), "settled")
        assert_balanced(self, ledger)

    def test_charge_below_hold_with_rounding_releases_exact_cents(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.333")  # rounds to 0.33
        self.assertEqual(ledger.snapshot().available, Decimal("9.67"))
        assert_balanced(self, ledger)

    def test_zero_charge_releases_full_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "0")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        assert_balanced(self, ledger)


class TestSettleAtHold(unittest.TestCase):
    def test_charge_exactly_at_hold_releases_nothing(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        entry = ledger.settle("a", "4")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(entry.excess, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().settled, Decimal("4.00"))
        assert_balanced(self, ledger)


class TestSettleAboveHold(unittest.TestCase):
    def test_excess_accepted_when_free_budget_covers_it(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")          # free = 6
        entry = ledger.settle("a", "7.50")  # excess 3.50 <= free 6
        self.assertEqual(entry.excess, Decimal("3.50"))
        self.assertEqual(entry.released, Decimal("0.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("2.50"))
        rec = ledger.reconcile()
        self.assertEqual(rec.excess_total, Decimal("3.50"))
        assert_balanced(self, ledger)

    def test_excess_exactly_equal_to_free_budget_accepted(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")          # free = 4
        ledger.settle("a", "8")           # excess 4 == free 4
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        assert_balanced(self, ledger)

    def test_excess_beyond_free_budget_refused_and_step_stays_open(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "2")          # free = 4
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", "8.01")    # excess 4.01 > free 4
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(ledger.step_state("a"), "reserved")
        self.assertEqual(len(ledger.audit_log()), 2)
        assert_balanced(self, ledger)

    def test_refused_excess_can_still_be_released(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "11")
        ledger.release("a")
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        assert_balanced(self, ledger)

    def test_excess_counted_in_later_budget_checks(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "9")           # excess 7, settled 9, free 1
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        ledger.reserve("b", "1")
        assert_balanced(self, ledger)


class TestReleaseAndReconcile(unittest.TestCase):
    def test_release_open_step_counts_as_released(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.release("a")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.reconcile().released_total, Decimal("3.00"))
        assert_balanced(self, ledger)

    def test_still_open_hold_counts_as_open(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        rec = ledger.reconcile()
        self.assertEqual(rec.open_holds, Decimal("3.00"))
        self.assertEqual(rec.settled_total, Decimal("0.00"))
        assert_balanced(self, ledger)

    def test_mixed_workflow_reconciles_after_every_step(self) -> None:
        ledger = CostLedger("20")
        assert_balanced(self, ledger)
        ledger.reserve("below", "5.00")
        assert_balanced(self, ledger)          # open
        ledger.reserve("exact", "4.00")
        assert_balanced(self, ledger)
        ledger.reserve("above", "3.00")
        assert_balanced(self, ledger)
        ledger.reserve("cancel", "2.00")
        assert_balanced(self, ledger)
        ledger.settle("below", "1.50")         # charged below
        assert_balanced(self, ledger)
        ledger.settle("exact", "4.00")         # charged exactly at hold
        assert_balanced(self, ledger)
        ledger.settle("above", "4.25")         # charged above, excess accepted
        assert_balanced(self, ledger)
        ledger.release("cancel")               # released
        assert_balanced(self, ledger)
        with self.assertRaises(LedgerError):
            ledger.settle("above", "1")        # refused transition
        assert_balanced(self, ledger)
        rec = ledger.reconcile()
        self.assertEqual(rec.holds_total, Decimal("14.00"))
        self.assertEqual(rec.excess_total, Decimal("1.25"))
        self.assertEqual(rec.settled_total, Decimal("9.75"))
        self.assertEqual(rec.released_total, Decimal("5.50"))
        self.assertEqual(rec.open_holds, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.25"))


class TestOverBudgetRefusal(unittest.TestCase):
    def test_hold_above_free_budget_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.00"))
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log()])
        assert_balanced(self, ledger)

    def test_hold_exactly_free_budget_accepted(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        assert_balanced(self, ledger)

    def test_refused_reserve_does_not_consume_step_id(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "6")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.step_state("a"), "reserved")

    def test_zero_cap_refuses_any_positive_hold(self) -> None:
        ledger = CostLedger("0")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "0.01")
        ledger.reserve("zero", "0")
        assert_balanced(self, ledger)


class TestInvalidInputs(unittest.TestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")

    def test_negative_hold_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        self.assertEqual(ledger.audit_log(), ())

    def test_negative_charge_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")
        self.assertEqual(ledger.step_state("a"), "reserved")
        assert_balanced(self, ledger)

    def test_blank_step_id_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("  ", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve(None, "1")  # type: ignore[arg-type]


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))
        assert_balanced(self, ledger)

    def test_duplicate_reservation_after_settle_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        assert_balanced(self, ledger)

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log(), ())

    def test_double_settle_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot(), before)
        assert_balanced(self, ledger)

    def test_settle_after_release_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        assert_balanced(self, ledger)

    def test_release_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_release_after_settle_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        assert_balanced(self, ledger)

    def test_double_release_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        assert_balanced(self, ledger)

    def test_step_state_unknown_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("1").step_state("nope")


if __name__ == "__main__":
    unittest.main()
