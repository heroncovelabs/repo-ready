import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_a11 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_float_bool_and_non_numeric(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)

    def test_sums_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rounded_amounts_are_recorded(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.345")
        remainder = ledger.settle("a", "1.114")
        self.assertEqual(remainder, Decimal("1.24"))
        self.assertEqual(ledger.snapshot().settled, Decimal("1.11"))


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100.00")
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
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        actions = [entry.action for entry in ledger.audit_log]
        self.assertEqual(actions, ["reserve", "settle"])

    def test_released_funds_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        self.assertEqual(ledger.release("a"), Decimal("7.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("10.00"))
        self.assertEqual(ledger.step_state("a"), StepState.RELEASED)


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("50.00")
        ledger.reserve("a", "30.00")
        with self.assertRaisesRegex(LedgerError, "exceeds available budget 20.00"):
            ledger.reserve("b", "20.01")
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "9.99")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.02")
        ledger.reserve("b", "0.01")

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaisesRegex(LedgerError, "already has a reservation"):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaisesRegex(LedgerError, "unreserved step"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "unreserved step"):
            ledger.release("ghost")

    def test_closed_steps_cannot_transition_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        for step_id in ("a", "b"):
            with self.subTest(step_id=step_id):
                with self.assertRaises(LedgerError):
                    ledger.settle(step_id, "1")
                with self.assertRaises(LedgerError):
                    ledger.release(step_id)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("100")
            ledger.reserve("fetch", "20")
            ledger.reserve("train", "50")
            ledger.settle("fetch", "12.50")
            ledger.release("train")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([entry.sequence for entry in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(entry.action, entry.step_id, str(entry.amount)) for entry in log],
            [
                ("reserve", "fetch", "20.00"),
                ("reserve", "train", "50.00"),
                ("settle", "fetch", "12.50"),
                ("release_remainder", "fetch", "7.50"),
                ("release", "train", "50.00"),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "100.00",
                "reserved": "0.00",
                "settled": "12.50",
                "released": "57.50",
                "available": "87.50",
            },
        )
        self.assertEqual(log[1].snapshot.available, Decimal("30.00"))


if __name__ == "__main__":
    unittest.main()
