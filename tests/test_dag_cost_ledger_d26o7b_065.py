import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_065 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("x", "1.004"), Decimal("1.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(LedgerError):
            to_cents("x", "abc")
        with self.assertRaises(LedgerError):
            to_cents("x", "NaN")

    def test_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.99", "0", "0", "0.01"))


class TestReserveAndSettle(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "4.00")
        result = ledger.settle("build", "2.755")
        self.assertEqual(result, snap("10.00", "0.00", "2.76", "1.24", "7.24"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("1.24"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "5")
        self.assertEqual(ledger.settle("s", "5"), snap("5", "0", "5", "0", "0"))

    def test_zero_settlement_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "3")
        self.assertEqual(ledger.settle("s", 0), snap("5", "0", "0", "3", "5"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.51")
        self.assertEqual(ledger.snapshot(), snap("10", "7.50", "0", "0", "2.50"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_exact_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.50")
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot(), snap("10", "2", "0", "0", "8"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        self.assertEqual(ledger.audit_log, ())

    def test_double_settlement_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot(), snap("10", "0", "1", "2", "9"))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "4.25")
            ledger.settle("train", "10")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("4.25"), Decimal("0.75")),
                ("settle", "train", Decimal("10.00"), Decimal("0.00")),
            ],
        )
        self.assertEqual(log[-1].balance, snap("20", "0", "14.25", "0.75", "5.75"))

    def test_snapshot_as_dict_uses_cent_strings(self) -> None:
        ledger = WorkflowCostLedger("12.5")
        ledger.reserve("a", "2")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "12.50",
                "reserved": "2.00",
                "settled": "0.00",
                "released": "0.00",
                "available": "10.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
