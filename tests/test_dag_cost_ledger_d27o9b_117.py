import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9b_117 import (
    BalanceSnapshot,
    LedgerError,
    OverBudgetError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(Decimal("1.1")), Decimal("1.10"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_negative_float_and_malformed_amounts(self) -> None:
        for bad in ("-0.01", Decimal("-1"), -5, 0.1, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)


class TestReservations(unittest.TestCase):
    def test_reserve_updates_snapshot_with_cent_rounding(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "0.105")
        ledger.reserve("b", "0.104")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.21"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("9.79"),
            ),
        )

    def test_sums_stay_exact_where_floats_would_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_reservation_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "4.00")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        with self.assertRaises(LedgerError):
            ledger.step("b")
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_the_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.60")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "0.41")
        ledger.reserve("b", "0.40")

    def test_rejects_duplicate_and_invalid_reservations(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "-1")
        for bad_id in ("", "  ", None):
            with self.subTest(bad_id=bad_id), self.assertRaises(LedgerError):
                ledger.reserve(bad_id, "1")

    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        record = ledger.settle("a", "1.255")
        self.assertEqual(record.state, StepState.SETTLED)
        self.assertEqual(record.settled, Decimal("1.26"))
        self.assertEqual(record.released, Decimal("1.74"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "1.26",
                "released": "1.74",
                "available": "8.74",
            },
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("2")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("2")
        ledger.reserve("a", "1.50")
        record = ledger.release("a")
        self.assertEqual(record.state, StepState.RELEASED)
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("1.50"))
        self.assertEqual(snap.available, Decimal("2.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_settling_or_releasing_unreserved_step_fails(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settling_twice_or_after_release_fails(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "1")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "0")

    def test_finished_step_cannot_be_reserved_again(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settlement_cannot_exceed_hold_or_be_negative(self) -> None:
        self.ledger.reserve("a", "1.00")
        before = self.ledger.snapshot()
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1.01")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-0.01")
        self.assertEqual(self.ledger.snapshot(), before)
        self.assertEqual(self.ledger.step("a").state, StepState.RESERVED)


class TestAuditLog(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("fetch", "2")
        ledger.reserve("build", "1.5")
        ledger.settle("fetch", "1.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self._run().audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, str(e.amount)) for e in log],
            [
                ("reserve", "fetch", "2.00"),
                ("reserve", "build", "1.50"),
                ("settle", "fetch", "1.25"),
                ("release", "fetch", "0.75"),
                ("release", "build", "1.50"),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "5.00",
                "reserved": "0.00",
                "settled": "1.25",
                "released": "2.25",
                "available": "3.75",
            },
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)

    def test_audit_log_is_read_only(self) -> None:
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
