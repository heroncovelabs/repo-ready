import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_005 import (
    RELEASE,
    RESERVE,
    SETTLE,
    BalanceSnapshot,
    CostLedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        cases = {
            "0.005": Decimal("0.01"),
            "0.0049": Decimal("0.00"),
            "1.235": Decimal("1.24"),
            "2.5": Decimal("2.50"),
            "7": Decimal("7.00"),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                value = to_cents(raw)
                self.assertEqual(value, expected)
                self.assertEqual(value.as_tuple().exponent, -2)

    def test_accepts_decimal_and_int(self) -> None:
        self.assertEqual(to_cents(Decimal("3.333")), Decimal("3.33"))
        self.assertEqual(to_cents(4), Decimal("4.00"))

    def test_rejects_negative_float_and_invalid(self) -> None:
        for bad in ("-0.01", "-0.001", Decimal("-5"), -1, 0.1, True, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad):
                with self.assertRaises(CostLedgerError):
                    to_cents(bad)


class TestReserve(unittest.TestCase):
    def test_holds_reduce_available_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("1.00"),
                reserved=Decimal("0.30"),
                settled=Decimal("0.00"),
                available=Decimal("0.70"),
            ),
        )

    def test_reserving_exactly_the_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "2.004")
        ledger.reserve("b", "2.996")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.50")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "2.51")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.50"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "6.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1.00")

    def test_negative_amounts_and_cap_are_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1.00")
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-0.50")

    def test_blank_step_id_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("  ", "1.00")


class TestSettleAndRelease(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("fetch", "5.00")
        entries = ledger.settle("fetch", "3.255")
        self.assertEqual([e.action for e in entries], [SETTLE, RELEASE])
        self.assertEqual(entries[0].amount, Decimal("3.26"))
        self.assertEqual(entries[1].amount, Decimal("1.74"))
        self.assertEqual(ledger.released_total, Decimal("1.74"))
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.26", "available": "16.74"},
        )

    def test_full_settlement_emits_no_release(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("a", "5.00")
        entries = ledger.settle("a", "5")
        self.assertEqual([e.action for e in entries], [SETTLE])
        self.assertEqual(ledger.released_total, Decimal("0.00"))

    def test_settling_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("a", "5.00")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("5.00"))

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        with self.assertRaises(CostLedgerError):
            ledger.settle("ghost", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.release("ghost")

    def test_closed_holds_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("a", "2.00")
        ledger.settle("a", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.release("a")
        ledger.reserve("b", "3.00")
        ledger.release("b")
        with self.assertRaises(CostLedgerError):
            ledger.settle("b", "1.00")
        with self.assertRaises(CostLedgerError):
            ledger.release("b")

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "4.00")
        entry = ledger.release("a")
        self.assertEqual((entry.action, entry.amount), (RELEASE, Decimal("4.00")))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))
        self.assertEqual(ledger.released_total, Decimal("4.00"))


class TestAuditLog(unittest.TestCase):
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "3.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "2.50")
        ledger.release("b")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self._run().audit_log
        self.assertEqual(
            [(e.sequence, e.action, e.step_id, str(e.amount)) for e in log],
            [
                (1, RESERVE, "a", "3.00"),
                (2, RESERVE, "b", "2.00"),
                (3, SETTLE, "a", "2.50"),
                (4, RELEASE, "a", "0.50"),
                (5, RELEASE, "b", "2.00"),
            ],
        )
        self.assertEqual(
            [e.snapshot.as_dict()["available"] for e in log],
            ["7.00", "5.00", "5.50", "5.50", "7.50"],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {"cap": "10.00", "reserved": "0.00", "settled": "2.50", "available": "7.50"},
        )

    def test_replay_is_deterministic(self) -> None:
        self.assertEqual(self._run().audit_log, self._run().audit_log)

    def test_rejected_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "1.01")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "0.10")
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
