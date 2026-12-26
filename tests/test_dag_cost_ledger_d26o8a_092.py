import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8a_092 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, available: str, released: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        available=Decimal(available),
        released=Decimal(released),
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "3.335")
        ledger.reserve("b", Decimal("0.004"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "3.34", "0.00", "6.67", "0.00"))

    def test_sums_are_exact_where_floats_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        ledger.settle("a", "0.10")
        ledger.settle("b", "0.20")
        self.assertEqual(ledger.snapshot().settled, Decimal("0.30"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")
        self.assertEqual(ledger.audit_log, ())


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "27.455")
        self.assertEqual(entry.amount, Decimal("27.46"))
        self.assertEqual(entry.released, Decimal("12.54"))
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "27.46", "72.54", "12.54"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        entry = ledger.settle("a", "20")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), snap("50.00", "0.00", "20.00", "30.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        entry = ledger.release("a")
        self.assertEqual(entry.released, Decimal("20.00"))
        self.assertEqual(ledger.snapshot(), snap("50.00", "0.00", "0.00", "50.00", "20.00"))
        self.assertEqual(ledger.step_state("a"), "released")

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), "reserved")

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "40.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot(), snap("100.00", "60.00", "0.00", "40.00", "0.00"))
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


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", -1)

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.release("a")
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
        ledger.reserve("a", "5")
        ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "3.00", "7.00", "4.00"))


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_balances(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "5")
        ledger.settle("a", "7.5")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            log[2],
            AuditEntry(
                seq=3,
                action="settle",
                step_id="a",
                amount=Decimal("7.50"),
                released=Decimal("2.50"),
                balance=snap("20.00", "5.00", "7.50", "7.50", "2.50"),
            ),
        )
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("12.345")
            ledger.reserve("x", "4.444")
            ledger.settle("x", "1.115")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {
                "cap": "12.35",
                "reserved": "0.00",
                "settled": "1.12",
                "available": "11.23",
                "released": "3.32",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
