import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_041 import (
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    StepState,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_sums_stay_exact(self) -> None:
        ledger = CostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.reserved, Decimal("0.30"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_rejects_float_negative_and_non_finite(self) -> None:
        for bad in (0.1, True, "-0.01", Decimal("-1"), "NaN", "Infinity", "abc"):
            with self.subTest(bad=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)


class TestReservations(unittest.TestCase):
    def test_reserve_updates_snapshot_and_audit(self) -> None:
        ledger = CostLedger("10.00")
        snapshot = ledger.reserve("extract", "3.333")
        self.assertEqual(
            snapshot,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("3.33"),
                settled=Decimal("0.00"),
                available=Decimal("6.67"),
            ),
        )
        self.assertEqual(ledger.step_state("extract"), StepState.HELD)
        self.assertEqual(ledger.audit_log[0].action, "reserve")

    def test_over_budget_refusal_leaves_state_unchanged(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "4.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot().available, Decimal("1.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("5.00")
        ledger.reserve("a", "5.00")
        ledger.settle("a", "4.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.51")
        ledger.reserve("b", "0.50")

    def test_rejects_negative_amount_and_duplicate_step(self) -> None:
        ledger = CostLedger("5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            CostLedger("-1")

    def test_rejects_empty_step_id(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("1").reserve("", "0.50")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("train", "6.00")
        snapshot = ledger.settle("train", "4.255")
        self.assertEqual(snapshot.reserved, Decimal("0.00"))
        self.assertEqual(snapshot.settled, Decimal("4.26"))
        self.assertEqual(snapshot.available, Decimal("5.74"))
        self.assertEqual(ledger.released, Decimal("1.74"))
        entry = ledger.audit_log[-1]
        self.assertEqual(entry.action, "settle")
        self.assertEqual(entry.amount, Decimal("4.26"))
        self.assertEqual(entry.released, Decimal("1.74"))
        self.assertEqual(ledger.step_state("train"), StepState.SETTLED)

    def test_release_returns_full_hold(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.50")
        snapshot = ledger.release("a")
        self.assertEqual(snapshot.available, Decimal("10.00"))
        self.assertEqual(ledger.released, Decimal("2.50"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.HELD)


class TestInvalidTransitions(unittest.TestCase):
    def test_settle_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("10").settle("ghost", "1.00")

    def test_release_unreserved_step(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("10").release("ghost")

    def test_double_settle_and_settle_after_release(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1.00")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "0.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.00")


class TestDeterminism(unittest.TestCase):
    def _run(self) -> CostLedger:
        ledger = CostLedger("20.00")
        ledger.reserve("fetch", "5.00")
        ledger.reserve("parse", "3.10")
        ledger.settle("fetch", "4.99")
        ledger.release("parse")
        return ledger

    def test_audit_log_is_ordered_and_reproducible(self) -> None:
        first = [entry.as_dict() for entry in self._run().audit_log]
        second = [entry.as_dict() for entry in self._run().audit_log]
        self.assertEqual(first, second)
        self.assertEqual([entry["seq"] for entry in first], [1, 2, 3, 4])
        self.assertEqual(
            [entry["action"] for entry in first], ["reserve", "reserve", "settle", "release"]
        )
        self.assertEqual(
            first[-1]["snapshot"],
            {"cap": "20.00", "reserved": "0.00", "settled": "4.99", "available": "15.01"},
        )

    def test_audit_log_is_read_only(self) -> None:
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
