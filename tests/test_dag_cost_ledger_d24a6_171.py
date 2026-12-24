import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_171 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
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
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "1.005")
        ledger.reserve("b", Decimal("2.004"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "3.01", "0.00", "0.00", "7.00"))

    def test_repeated_thirds_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        ledger.settle("a", "0.333")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.66", "0.33", "0.00", "0.01"))

    def test_all_values_are_decimal(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 2)
        for value in vars(ledger.snapshot()).values():
            self.assertIsInstance(value, Decimal)

    def test_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        result = ledger.settle("build", "27.35")
        self.assertEqual(result, snap("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_exact_settlement_has_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_zero_charge_refunds_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.settle("a", "0"), snap("10.00", "0.00", "0.00", "4.00", "10.00"))

    def test_released_hold_frees_budget(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.release("a"), snap("10.00", "0.00", "0.00", "10.00", "10.00"))
        self.assertEqual(ledger.step_state("a"), "released")
        ledger.reserve("b", "10")

    def test_settle_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), "held")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "0.00", "20.00"))
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4")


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

    def test_invalid_and_non_finite_amounts_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_or_release_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        for action in (lambda: ledger.settle("a", "1"), lambda: ledger.release("a"),
                       lambda: ledger.settle("b", "1"), lambda: ledger.release("b")):
            with self.assertRaises(LedgerError):
                action()

    def test_rejected_operations_leave_no_audit_entry(self) -> None:
        ledger = WorkflowCostLedger("1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "2")
        self.assertEqual(ledger.audit_log, ())


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.50")
        ledger.release("train")
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "fetch", Decimal("5.00"),
                           snap("20.00", "5.00", "0.00", "0.00", "15.00")),
                AuditEntry(2, "reserve", "train", Decimal("10.00"),
                           snap("20.00", "15.00", "0.00", "0.00", "5.00")),
                AuditEntry(3, "settle", "fetch", Decimal("3.50"),
                           snap("20.00", "10.00", "3.50", "1.50", "6.50")),
                AuditEntry(4, "release", "fetch", Decimal("1.50"),
                           snap("20.00", "10.00", "3.50", "1.50", "6.50")),
                AuditEntry(5, "release", "train", Decimal("10.00"),
                           snap("20.00", "0.00", "3.50", "11.50", "16.50")),
            ),
        )

    def test_identical_runs_are_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.115")
            return ledger.audit_log

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
