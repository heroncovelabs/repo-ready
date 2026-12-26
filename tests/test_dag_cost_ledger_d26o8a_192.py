import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_192 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.105"), Decimal("0.11"))
        self.assertEqual(to_cents("x", "0.104"), Decimal("0.10"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.1")
        ledger.reserve("b", "0.2")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.30", "0.00", "0.00"))

    def test_rounded_hold_and_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1.005")
        balance = ledger.settle("a", "0.3333")
        self.assertEqual(balance, snap("10.00", "0.00", "0.33", "9.67"))
        self.assertEqual(ledger.released_total, Decimal("0.68"))

    def test_floats_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40")
        balance = ledger.settle("build", "25.50")
        self.assertEqual(balance, snap("100.00", "0.00", "25.50", "74.50"))
        self.assertEqual(ledger.released_total, Decimal("14.50"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_full_and_zero_settlement(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "10")
        ledger.settle("b", "0")
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "10.00", "90.00"))
        self.assertEqual(ledger.released_total, Decimal("20.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        balance = ledger.release("a")
        self.assertEqual(balance, snap("50.00", "0.00", "0.00", "50.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "20")
        ledger.reserve("b", "30")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "20.00", "0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot(), snap("100.00", "60.00", "0.00", "40.00"))
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)
        self.assertEqual(ledger.snapshot(), snap("100.00", "10.00", "0.00", "90.00"))


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_invalid_and_non_finite_amounts_are_rejected(self) -> None:
        for value in ("abc", "NaN", "Infinity"):
            with self.subTest(value=value), self.assertRaises(LedgerError):
                self.ledger.reserve("a", value)

    def test_duplicate_reservation_is_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_settling_twice_is_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")

    def test_settling_released_step_is_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.release("a")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        self.assertEqual(self.ledger.snapshot(), snap("100.00", "0.00", "0.00", "100.00"))


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_snapshot_to_dict_uses_cent_strings(self) -> None:
        ledger = WorkflowCostLedger("12.5")
        ledger.reserve("a", "2")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {"cap": "12.50", "reserved": "2.00", "settled": "0.00", "available": "10.50"},
        )

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("100")
            ledger.reserve("fetch", "10")
            ledger.reserve("build", "30")
            ledger.settle("fetch", "7.25")
            ledger.release("build")
            return [entry.to_dict() for entry in ledger.audit_log]

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([entry["sequence"] for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry["action"], entry["step_id"]) for entry in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("release", "build")],
        )
        self.assertEqual(
            log[2],
            {
                "sequence": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "7.25",
                "released": "2.75",
                "balance": {
                    "cap": "100.00",
                    "reserved": "30.00",
                    "settled": "7.25",
                    "available": "62.75",
                },
            },
        )
        self.assertEqual(log[3]["released"], "30.00")
        self.assertEqual(log[3]["balance"]["available"], "92.75")

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
