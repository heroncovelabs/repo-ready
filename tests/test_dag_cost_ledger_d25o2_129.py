import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_129 import (
    BalanceSnapshot,
    CostLedger,
    LedgerError,
    OverBudgetError,
    StepState,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("x", "0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("x", "0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("x", "2.675"), Decimal("2.68"))
        self.assertEqual(to_cents("x", 3), Decimal("3.00"))

    def test_rejects_float_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            to_cents("x", 0.1)
        with self.assertRaises(TypeError):
            to_cents("x", True)
        with self.assertRaises(ValueError):
            to_cents("x", "abc")
        with self.assertRaises(ValueError):
            to_cents("x", "NaN")

    def test_many_small_holds_sum_exactly(self) -> None:
        ledger = CostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rounded_amounts_are_recorded(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.333")
        ledger.settle("a", "1.115")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.12"))
        self.assertEqual(snap.released, Decimal("2.21"))
        self.assertEqual(snap.available, Decimal("8.88"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = CostLedger("100.00")
        ledger.reserve("build", "40.00")
        snap = ledger.settle("build", "27.35")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_full_charge_releases_nothing(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        snap = ledger.settle("a", "20")
        self.assertEqual(snap.settled, Decimal("20.00"))
        self.assertEqual(snap.released, Decimal("0.00"))

    def test_actual_above_hold_is_refused(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "20.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_release_frees_whole_hold(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "20")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("50.00"))


class TestBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "60")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "40.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "60")
        self.assertEqual(ledger.reserve("b", "40").available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "80")
        ledger.settle("a", "70")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "30.01")
        self.assertEqual(ledger.reserve("b", "30").available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("missing", "1")
        with self.assertRaises(LedgerError):
            ledger.release("missing")

    def test_settled_or_released_steps_cannot_transition(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.reserve("b", "2")
        ledger.settle("a", "1")
        ledger.release("b")
        for action in (lambda: ledger.settle("a", "1"), lambda: ledger.release("a")):
            with self.assertRaises(LedgerError):
                action()
        for action in (lambda: ledger.settle("b", "1"), lambda: ledger.release("b")):
            with self.assertRaises(LedgerError):
                action()
        self.assertEqual(len(ledger.audit_log), 4)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> CostLedger:
            ledger = CostLedger("25")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "15")
            ledger.settle("fetch", "4.50")
            ledger.release("train")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([entry.sequence for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id) for entry in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(log[1].balance.available, Decimal("5.00"))
        self.assertEqual(log[3].released, Decimal("15.00"))
        self.assertEqual(
            first.snapshot().to_dict(),
            {
                "cap": "25.00",
                "reserved": "0.00",
                "settled": "4.50",
                "released": "15.50",
                "available": "20.50",
            },
        )


if __name__ == "__main__":
    unittest.main()
