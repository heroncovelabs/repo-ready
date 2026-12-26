import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7c_192 import (
    RELEASED,
    RESERVED,
    SETTLED,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("1.005"), Decimal("1.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_floats_and_non_numeric(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)  # type: ignore[arg-type]

    def test_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_reserve_amount_is_rounded_before_cap_check(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "9.994")
        self.assertEqual(ledger.snapshot().reserved, Decimal("9.99"))
        ledger.reserve("b", "0.005")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("extract", "40.00")
        snap = ledger.settle("extract", "27.355")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.36"),
                released=Decimal("12.64"),
                available=Decimal("72.64"),
            ),
        )
        self.assertEqual(ledger.step_state("extract"), SETTLED)

    def test_full_charge_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        snap = ledger.settle("a", "5.00")
        self.assertEqual(snap.released, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("a", "7.50")
        snap = ledger.release("a")
        self.assertEqual(snap.released, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("20.00"))
        self.assertEqual(ledger.step_state("a"), RELEASED)

    def test_released_funds_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "8.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_settlement_cannot_exceed_hold(self) -> None:
        ledger = WorkflowCostLedger("100.00")
        ledger.reserve("a", "10.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), RESERVED)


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

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.release("a")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        with self.assertRaises(LedgerError):
            ledger.step_state("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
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
    def _run(self) -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "30")
        ledger.reserve("train", "50")
        ledger.settle("fetch", "12.50")
        ledger.release("train")
        return ledger

    def test_entries_are_ordered_with_balances(self) -> None:
        log = self._run().audit_log
        self.assertEqual([entry.seq for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id) for entry in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(log[2].released, Decimal("17.50"))
        self.assertEqual(
            log[-1].to_dict(),
            {
                "seq": 4,
                "action": "release",
                "step_id": "train",
                "amount": "0.00",
                "released": "50.00",
                "balance": {
                    "cap": "100.00",
                    "reserved": "0.00",
                    "settled": "12.50",
                    "released": "67.50",
                    "available": "87.50",
                },
            },
        )

    def test_output_is_deterministic(self) -> None:
        first = [entry.to_dict() for entry in self._run().audit_log]
        second = [entry.to_dict() for entry in self._run().audit_log]
        self.assertEqual(first, second)

    def test_audit_log_is_read_only(self) -> None:
        ledger = self._run()
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
