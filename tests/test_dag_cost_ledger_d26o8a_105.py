import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_105 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        snap = ledger.reserve("fetch", "0.125")
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.13"))
        self.assertEqual(snap.available, Decimal("9.88"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_floats_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)

    def test_invalid_and_non_finite_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                available=Decimal("72.65"),
            ),
        )
        step = ledger.step("build")
        self.assertEqual(step.state, "settled")
        self.assertEqual(step.released, Decimal("12.65"))
        self.assertEqual(ledger.total_released, Decimal("12.65"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.settle("a", "4")
        self.assertEqual(ledger.step("a").released, Decimal("0.00"))

    def test_release_frees_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.total_released, Decimal("6.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "3")
        snap = ledger.reserve("b", "7")
        self.assertEqual(snap.available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        snap = ledger.reserve("b", "20")
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_settlement_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step("a").state, "reserved")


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

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("8.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("5.00"), Decimal("0.00")),
                ("settle", "a", Decimal("6.50"), Decimal("1.50")),
                ("release", "b", Decimal("0.00"), Decimal("5.00")),
            ],
        )
        self.assertEqual(
            log[2].snapshot.as_dict(),
            {"cap": "20.00", "reserved": "5.00", "settled": "6.50", "available": "8.50"},
        )
        self.assertEqual(log[-1].snapshot, ledger.snapshot())

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = WorkflowCostLedger("12.34")
            ledger.reserve("x", "5.555")
            ledger.settle("x", "1.111")
            return [e.snapshot.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
