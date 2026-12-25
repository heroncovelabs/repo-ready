import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_105 import (
    RELEASED,
    SETTLED,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_sum_of_thirds_stays_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, Decimal("1") / Decimal("3"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.99"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_negative_zero_normalized(self) -> None:
        self.assertEqual(str(to_cents("-0")), "0.00")

    def test_rejects_float_and_non_numbers(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.755")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )
        record = ledger.step("build")
        self.assertEqual(record.status, SETTLED)
        self.assertEqual(record.charged, Decimal("2.76"))
        self.assertEqual(record.released, Decimal("1.24"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5")
        self.assertEqual(snap.settled, Decimal("5.00"))
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        snap = ledger.release("a")
        self.assertEqual(ledger.step("a").status, RELEASED)
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("3.00"))
        self.assertEqual(snap.available, Decimal("5.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget 4.00"):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_settle_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")

    def test_reservation_after_settlement_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "has no reservation"):
            self.ledger.settle("ghost", "1")

    def test_release_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "0.50")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            self.ledger.settle("a", "0.50")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.release("a")
        with self.assertRaisesRegex(LedgerError, "already released"):
            self.ledger.settle("a", "1")

    def test_blank_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve(" ", "1")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.333")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_balances(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, str(e.amount), str(e.released)) for e in log],
            [
                ("reserve", "fetch", "5.00", "0.00"),
                ("reserve", "train", "10.00", "0.00"),
                ("settle", "fetch", "3.33", "1.67"),
                ("release", "train", "0.00", "10.00"),
            ],
        )
        self.assertEqual(
            log[-1].balance.to_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.33",
                "released": "11.67",
                "available": "16.67",
            },
        )

    def test_snapshots_are_deterministic(self) -> None:
        self.assertEqual(self.run_workflow().audit_log, self.run_workflow().audit_log)
        self.assertEqual(self.run_workflow().snapshot(), self.run_workflow().snapshot())

    def test_all_values_are_decimal(self) -> None:
        for entry in self.run_workflow().audit_log:
            for value in (entry.amount, entry.released, *vars(entry.balance).values()):
                self.assertIsInstance(value, Decimal)


if __name__ == "__main__":
    unittest.main()
