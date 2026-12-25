import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_311 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedgerError,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "10.005"), Decimal("10.01"))
        self.assertEqual(to_cents("x", "10.004"), Decimal("10.00"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))
        self.assertEqual(str(to_cents("x", Decimal("0.1"))), "0.10")

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)

    def test_rejects_invalid_and_non_finite(self) -> None:
        for value in ("abc", "NaN", "Infinity"):
            with self.assertRaises(CostLedgerError):
                to_cents("x", value)

    def test_thirds_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.333")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.99", "0.00", "0.01"))
        with self.assertRaises(CostLedgerError):
            ledger.reserve("d", "0.015")
        ledger.reserve("d", "0.014")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        balance = ledger.settle("build", "27.455")
        self.assertEqual(balance, snap("100.00", "0.00", "27.46", "72.54"))
        self.assertEqual(ledger.released_usd, Decimal("12.54"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.54"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("s", "10")
        self.assertEqual(ledger.settle("s", "10"), snap("10.00", "0.00", "10.00", "0.00"))
        self.assertEqual(ledger.released_usd, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("s", "4.25")
        self.assertEqual(ledger.release("s"), snap("10.00", "0.00", "0.00", "10.00"))
        self.assertEqual(ledger.released_usd, Decimal("4.25"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "20")
        ledger.reserve("b", "30")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "20.00", "0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot(), snap("100.00", "10.00", "0.00", "90.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("25.00")
        ledger.reserve("a", "20.00")
        with self.assertRaisesRegex(CostLedgerError, "exceeds available budget 5.00"):
            ledger.reserve("b", "5.01")
        self.assertEqual(ledger.snapshot(), snap("25.00", "20.00", "0.00", "5.00"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "5.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "9")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "1.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already has a reservation"):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(CostLedgerError, "no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(CostLedgerError, "no reservation"):
            ledger.release("ghost")

    def test_double_reconciliation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "2")
        with self.assertRaisesRegex(CostLedgerError, "already reconciled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already reconciled"):
            ledger.release("a")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "30")
        ledger.reserve("train", "50")
        ledger.settle("fetch", "12.50")
        ledger.release("train")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            log[2],
            AuditEntry(
                seq=3,
                action="settle",
                step_id="fetch",
                amount=Decimal("12.50"),
                released=Decimal("17.50"),
                balance=snap("100.00", "50.00", "12.50", "37.50"),
            ),
        )
        self.assertEqual(log[3].balance, snap("100.00", "0.00", "12.50", "87.50"))

    def test_as_dict_is_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("5")
            ledger.reserve("a", "2.5")
            ledger.settle("a", "1")
            return [e.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())
        self.assertEqual(
            run()[-1],
            {
                "seq": 2,
                "action": "settle",
                "step_id": "a",
                "amount": "1.00",
                "released": "1.50",
                "balance": {"cap": "5.00", "reserved": "0.00", "settled": "1.00", "available": "4.00"},
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
