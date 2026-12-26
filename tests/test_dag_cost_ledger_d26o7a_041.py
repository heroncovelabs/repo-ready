import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_041 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        self.assertEqual(ledger.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(ledger.reserve("b", "0.124"), Decimal("0.12"))
        self.assertEqual(ledger.snapshot().available, Decimal("9.76"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(0.1)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 1.5)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "abc")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_on_settlement(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        remainder = ledger.settle("build", "27.35")
        self.assertEqual(remainder, Decimal("12.65"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_zero_charge_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3.50")
        self.assertEqual(ledger.settle("a", "0"), Decimal("3.50"))
        self.assertEqual(ledger.snapshot().available, Decimal("10.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.release("a"), Decimal("4.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_settle_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("2.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.001")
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

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        with self.assertRaises(LedgerError):
            ledger.release("b")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("train", "10")
        ledger.settle("fetch", "3.25")
        ledger.release("train")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00")),
                ("reserve", "train", Decimal("10.00")),
                ("settle", "fetch", Decimal("3.25")),
                ("release", "fetch", Decimal("1.75")),
                ("release", "train", Decimal("10.00")),
            ],
        )
        self.assertIsInstance(log[0], AuditEntry)
        self.assertEqual(log[1].balance.available, Decimal("5.00"))
        self.assertEqual(
            log[-1].as_dict(),
            {
                "seq": 5,
                "action": "release",
                "step_id": "train",
                "amount": "10.00",
                "balance": {
                    "cap": "20.00",
                    "reserved": "0.00",
                    "settled": "3.25",
                    "released": "11.75",
                    "available": "16.75",
                },
            },
        )

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "1.111")
            ledger.reserve("y", "2.225")
            ledger.settle("y", "2")
            return [e.as_dict() for e in ledger.audit_log]

        self.assertEqual(run(), run())

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
