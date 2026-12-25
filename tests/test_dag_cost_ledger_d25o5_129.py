import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o5_129 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "0.105"), Decimal("0.11"))
        self.assertEqual(ledger.reserve("b", "0.104"), Decimal("0.10"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.21"))

    def test_sums_are_exact_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_float_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("build", "2.50")
        self.assertEqual(ledger.settle("build", "1.755"), Decimal("0.74"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("5.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("1.76"),
                released=Decimal("0.74"),
                available=Decimal("3.24"),
            ),
        )

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("3")
        ledger.reserve("a", "3")
        ledger.settle("a", "1")
        self.assertEqual(ledger.reserve("b", "2"), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("4")
        ledger.reserve("a", "1.25")
        self.assertEqual(ledger.release("a"), Decimal("1.25"))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.reserved, Decimal("0.00"))
        self.assertEqual(snapshot.released, Decimal("1.25"))
        self.assertEqual(snapshot.available, Decimal("4.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "0.60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.41")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.60"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.90")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.11")
        self.assertEqual(ledger.reserve("b", "0.10"), Decimal("0.10"))

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_invalid_and_non_finite_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for value in ("abc", "NaN", "Infinity"):
            with self.subTest(value=value), self.assertRaises(LedgerError):
                ledger.reserve("a", value)

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_closed_steps_cannot_be_settled_or_released_again(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        for step_id in ("a", "b"):
            with self.subTest(step_id=step_id):
                with self.assertRaises(LedgerError):
                    ledger.settle(step_id, "0")
                with self.assertRaises(LedgerError):
                    ledger.release(step_id)


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_snapshot_dict_has_fixed_order(self) -> None:
        ledger = WorkflowCostLedger("2")
        ledger.reserve("a", "0.5")
        self.assertEqual(
            list(ledger.snapshot().as_dict().items()),
            [
                ("cap", "2.00"),
                ("reserved", "0.50"),
                ("settled", "0.00"),
                ("released", "0.00"),
                ("available", "1.50"),
            ],
        )

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "2")
            ledger.reserve("build", "3")
            ledger.settle("fetch", "1.50")
            ledger.release("build")
            return ledger

        log = run().audit_log
        self.assertEqual(log, run().audit_log)
        self.assertEqual([entry.sequence for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id, entry.amount, entry.released) for entry in log],
            [
                ("reserve", "fetch", Decimal("2.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("3.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("1.50"), Decimal("0.50")),
                ("release", "build", Decimal("3.00"), Decimal("3.00")),
            ],
        )
        self.assertEqual(log[1].balance.available, Decimal("5.00"))
        self.assertEqual(log[-1].balance.available, Decimal("8.50"))


if __name__ == "__main__":
    unittest.main()
