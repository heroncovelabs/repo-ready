import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_005 import (
    RELEASED,
    RESERVED,
    SETTLED,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_float_and_invalid_values(self) -> None:
        for bad in (0.1, True, "abc", "NaN", "Infinity", None):
            with self.subTest(bad=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)  # type: ignore[arg-type]

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00"))


class TestReserveAndSettle(unittest.TestCase):
    def test_reserve_holds_budget(self) -> None:
        ledger = WorkflowCostLedger(Decimal("10"))
        result = ledger.reserve("fetch", "4.50")
        self.assertEqual(result, snap("10.00", "4.50", "0.00", "5.50"))
        self.assertEqual(ledger.step_state("fetch"), RESERVED)

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "6.00")
        result = ledger.settle("build", "3.255")
        self.assertEqual(result, snap("10.00", "0.00", "3.26", "6.74"))
        self.assertEqual(ledger.released, Decimal("2.74"))
        self.assertEqual(ledger.step_state("build"), SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual(ledger.released, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        result = ledger.release("a")
        self.assertEqual(result, snap("5.00", "0.00", "0.00", "5.00"))
        self.assertEqual(ledger.released, Decimal("2.00"))
        self.assertEqual(ledger.step_state("a"), RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "3.01")
        self.assertEqual(ledger.snapshot(), snap("10.00", "7.00", "0.00", "3.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_exact_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.00")
        ledger.reserve("b", "3.00")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), RESERVED)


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
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_settle_or_release_after_completion_rejected(self) -> None:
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
            ledger.settle("b", "0")


class TestAuditLog(unittest.TestCase):
    def run_workflow(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("fetch", "5.00")
        ledger.reserve("build", "8.00")
        ledger.settle("fetch", "4.25")
        ledger.release("build")
        return ledger

    def test_entries_are_ordered_with_snapshots(self) -> None:
        log = self.run_workflow().audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "build", Decimal("8.00")),
                (3, "settle", "fetch", Decimal("4.25")),
                (4, "release", "fetch", Decimal("0.75")),
                (5, "release", "build", Decimal("8.00")),
            ],
        )
        self.assertEqual(log[2].balance, snap("20.00", "8.00", "4.25", "7.75"))
        self.assertEqual(log[-1].balance, snap("20.00", "0.00", "4.25", "15.75"))

    def test_output_is_deterministic(self) -> None:
        first = [e.as_dict() for e in self.run_workflow().audit_log]
        second = [e.as_dict() for e in self.run_workflow().audit_log]
        self.assertEqual(first, second)
        self.assertEqual(
            first[-1]["balance"],
            {"cap": "20.00", "reserved": "0.00", "settled": "4.25", "available": "15.75"},
        )


if __name__ == "__main__":
    unittest.main()
