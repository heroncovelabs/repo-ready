import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_155 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.124"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.25"))
        self.assertEqual(snap.available, Decimal("9.76"))

    def test_repeated_small_charges_are_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "ten")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")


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
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual(ledger.snapshot().released, Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4.50")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.50"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_settle_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestBudgetCap(unittest.TestCase):
    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_becomes_available(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")
        ledger.settle("a", "45")
        ledger.reserve("b", "5")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.001")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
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
    def test_entries_are_ordered_and_carry_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.20")
        ledger.release("train")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00")),
                ("reserve", "train", Decimal("10.00")),
                ("settle", "fetch", Decimal("3.20")),
                ("release", "fetch", Decimal("1.80")),
                ("release", "train", Decimal("10.00")),
            ],
        )
        self.assertEqual(log[1].snapshot.available, Decimal("5.00"))
        self.assertEqual(log[-1].snapshot, ledger.snapshot())

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, str]]:
            ledger = WorkflowCostLedger("12.5")
            ledger.reserve("a", "7.255")
            ledger.settle("a", "6")
            return [e.snapshot.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())
        self.assertEqual(
            run()[-1],
            {
                "cap": "12.50",
                "reserved": "0.00",
                "settled": "6.00",
                "released": "1.26",
                "available": "6.50",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
