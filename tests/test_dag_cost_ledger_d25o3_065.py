import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o3_065 import (
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    StepState,
    to_cents,
)


def _snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "1.235"), Decimal("1.24"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_repeated_tenths_sum_exactly(self) -> None:
        ledger = CostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.reserved, Decimal("1.00"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_sub_cent_amounts_round_on_entry(self) -> None:
        ledger = CostLedger("10.004")
        ledger.reserve("a", "3.335")
        ledger.settle("a", "1.114")
        self.assertEqual(ledger.snapshot(), _snap("10.00", "0.00", "1.11", "2.23", "8.89"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            CostLedger(10.0)
        with self.assertRaises(TypeError):
            CostLedger(True)
        with self.assertRaises(LedgerError):
            CostLedger("ten")
        with self.assertRaises(LedgerError):
            CostLedger("NaN")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("build", "40.00")
        snapshot = ledger.settle("build", "27.35")
        self.assertEqual(snapshot, _snap("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_settle_full_hold_releases_nothing(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "50")
        self.assertEqual(ledger.settle("a", "50"), _snap("50.00", "0.00", "50.00", "0.00", "0.00"))

    def test_settle_zero_refunds_entire_hold(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        self.assertEqual(ledger.settle("a", "0"), _snap("50.00", "0.00", "0.00", "20.00", "50.00"))

    def test_release_returns_hold(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        self.assertEqual(ledger.release("a"), _snap("50.00", "0.00", "0.00", "20.00", "50.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reserve_past_cap_is_refused(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "60")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget 40.00"):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot(), _snap("100.00", "60.00", "0.00", "0.00", "40.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reserve_exactly_to_cap_is_allowed(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "60")
        ledger.reserve("b", "40")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settle_above_hold_is_refused(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.release("ghost")
        with self.assertRaisesRegex(LedgerError, "no reservation"):
            ledger.step_state("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle("a", "1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "already released"):
            ledger.settle("b", "1")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> CostLedger:
            ledger = CostLedger("25")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "15")
            ledger.settle("fetch", "3.50")
            ledger.release("train")
            return ledger

        ledger = run()
        log = ledger.audit_log
        self.assertEqual([entry.seq for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id, entry.amount, entry.released) for entry in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("15.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.50"), Decimal("1.50")),
                ("release", "train", Decimal("0.00"), Decimal("15.00")),
            ],
        )
        self.assertEqual(log[1].balance, _snap("25.00", "20.00", "0.00", "0.00", "5.00"))
        self.assertEqual(log[-1].balance, ledger.snapshot())
        self.assertEqual(log, run().audit_log)

    def test_snapshot_as_dict(self) -> None:
        ledger = CostLedger("12.5")
        ledger.reserve("a", "2")
        self.assertEqual(
            ledger.snapshot().as_dict(),
            {
                "cap": "12.50",
                "reserved": "2.00",
                "settled": "0.00",
                "released": "0.00",
                "available": "10.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
