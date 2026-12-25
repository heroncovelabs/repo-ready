import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_053 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.005")
        ledger.reserve("b", Decimal("2.004"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("3.01"))
        self.assertEqual(snap.available, Decimal("6.99"))
        self.assertEqual(str(snap.cap), "10.00")

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_float_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)  # type: ignore[arg-type]


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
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
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")
        ledger.settle("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "4.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused_without_side_effects(self) -> None:
        ledger = WorkflowCostLedger("25.00")
        ledger.reserve("a", "20.00")
        before = ledger.snapshot()
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("b", "5.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_invalid_decimal_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "NaN")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")
        with self.assertRaises(LedgerError):
            self.ledger.step_state("ghost")

    def test_settle_or_release_after_terminal_state_rejected(self) -> None:
        self.ledger.reserve("a", "2")
        self.ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "2")
        self.ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already released"):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("100")
            ledger.reserve("fetch", "10")
            ledger.reserve("build", "30")
            ledger.settle("fetch", "7.50")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(log[2].amount, Decimal("7.50"))
        self.assertEqual(log[2].released, Decimal("2.50"))
        self.assertEqual(
            log[-1].balance.as_dict(),
            {
                "cap": "100.00",
                "reserved": "0.00",
                "settled": "7.50",
                "released": "32.50",
                "available": "92.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
