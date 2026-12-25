import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_005 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "1.235"), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)

    def test_rejects_invalid_and_non_finite(self) -> None:
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                to_cents("x", bad)

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        hold = ledger.settle("build", "2.755")
        self.assertEqual(hold.state, "settled")
        self.assertEqual(hold.settled, Decimal("2.76"))
        self.assertEqual(hold.released, Decimal("1.24"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        hold = ledger.settle("a", "5")
        self.assertEqual(hold.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        ledger.release("a")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step("a").state, "reserved")


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "4.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_negative_amounts_are_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")


class TestInvalidTransitions(unittest.TestCase):
    def test_duplicate_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_double_settle_and_settle_after_release_are_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_empty_step_id_is_refused(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("10").reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "2.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("4.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("3.00"), Decimal("0.00")),
                ("settle", "a", Decimal("2.50"), Decimal("1.50")),
                ("release", "b", Decimal("0.00"), Decimal("3.00")),
            ],
        )
        self.assertEqual(log[1].balance.available, Decimal("3.00"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.50",
                "released": "4.50",
                "available": "7.50",
            },
        )

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("x", "5.555")
            ledger.settle("x", "1.111")
            return [e.balance.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
