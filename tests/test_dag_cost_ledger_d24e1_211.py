import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_211 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestWorkflowCostLedger(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("0.00"),
                released=Decimal("0.00"),
                available=Decimal("10.00"),
            ),
        )
        self.assertEqual(ledger.audit_log, ())

    def test_exact_cent_rounding(self) -> None:
        ledger = WorkflowCostLedger(Decimal("1.005"))
        ledger.reserve("a", "0.105")
        ledger.reserve("b", Decimal("0.104"))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.cap, Decimal("1.01"))
        self.assertEqual(snapshot.reserved, Decimal("0.21"))
        self.assertEqual(snapshot.available, Decimal("0.80"))
        self.assertEqual(str(snapshot.available), "0.80")

    def test_repeated_tenths_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
            ledger.settle(step, "0.1")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.settled, Decimal("0.30"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("plan", "2.50")
        snapshot = ledger.settle("plan", "1.75")
        self.assertEqual(snapshot.reserved, Decimal("0.00"))
        self.assertEqual(snapshot.settled, Decimal("1.75"))
        self.assertEqual(snapshot.released, Decimal("0.75"))
        self.assertEqual(snapshot.available, Decimal("3.25"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("0.75"))

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.40")
        ledger.settle("a", "0.60")
        snapshot = ledger.reserve("b", "0.40")
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_over_budget_refusal_leaves_state_unchanged(self) -> None:
        ledger = WorkflowCostLedger("3.00")
        ledger.reserve("a", "2.00")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("1.00"))

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", Decimal("-0.50"))

    def test_rejects_float_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "NaN")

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
            ledger.settle("ghost", "0")

    def test_double_settlement_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled, Decimal("1.00"))

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "4.50")
            ledger.settle("fetch", "2.25")
            ledger.settle("build", "4.50")
            return [entry.to_dict() for entry in ledger.audit_log]

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([entry["sequence"] for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry["action"], entry["step_id"]) for entry in log],
            [("reserve", "fetch"), ("reserve", "build"), ("settle", "fetch"), ("settle", "build")],
        )
        self.assertEqual(
            log[2],
            {
                "sequence": 3,
                "action": "settle",
                "step_id": "fetch",
                "amount": "2.25",
                "released": "0.75",
                "balance": {
                    "cap": "10.00",
                    "reserved": "4.50",
                    "settled": "2.25",
                    "released": "0.75",
                    "available": "3.25",
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
