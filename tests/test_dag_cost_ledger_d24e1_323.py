import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_323 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_float_bool_negative_and_non_finite(self) -> None:
        for bad in (0.1, True, "-0.01", Decimal("-1"), "NaN", "Infinity", "abc", None):
            with self.subTest(value=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)  # type: ignore[arg-type]


class TestWorkflowCostLedger(unittest.TestCase):
    def test_cent_rounding_keeps_balances_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(3):
            ledger.reserve(f"s{index}", "0.333")
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.99"))
        self.assertEqual(ledger.available, Decimal("0.01"))
        for index in range(3):
            ledger.settle(f"s{index}", "0.3333")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.99"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("build", "4.00")
        record = ledger.settle("build", "2.755")
        self.assertEqual(record.settled, Decimal("2.76"))
        self.assertEqual(record.released, Decimal("1.24"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.76"),
                released=Decimal("1.24"),
                available=Decimal("7.24"),
            ),
        )

    def test_full_settlement_emits_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "2")
        ledger.settle("a", "2")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        record = ledger.release("a")
        self.assertEqual(record.status, "released")
        self.assertEqual(ledger.snapshot().released, Decimal("3.00"))
        self.assertEqual(ledger.available, Decimal("5.00"))

    def test_over_budget_refusal(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.settle("a", "5.00")
        ledger.reserve("b", "5.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.available, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log), 4)
        with self.assertRaises(LedgerError):
            ledger.step("c")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "3.50")
            ledger.release("train")
            return [entry.as_dict() for entry in ledger.audit_log]

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e["sequence"] for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e["action"], e["step_id"], e["amount"]) for e in log],
            [
                ("reserve", "fetch", "5.00"),
                ("reserve", "train", "10.00"),
                ("settle", "fetch", "3.50"),
                ("release", "fetch", "1.50"),
                ("release", "train", "10.00"),
            ],
        )
        self.assertEqual(
            log[-1]["snapshot"],
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "3.50",
                "released": "11.50",
                "available": "16.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
