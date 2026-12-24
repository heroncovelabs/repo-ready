import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_c11 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_ledger_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.settled, Decimal("0.30"))
        self.assertEqual(snapshot.available, Decimal("0.70"))

    def test_sub_cent_inputs_round_before_cap_check(self) -> None:
        ledger = WorkflowCostLedger("10.004")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.00"))
        ledger.reserve("a", "9.995")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_rejects_float_bool_and_non_finite(self) -> None:
        for bad in (0.1, True, None, "NaN", "Infinity", "abc"):
            with self.subTest(value=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        snapshot = ledger.settle("build", "27.345")
        self.assertEqual(
            snapshot,
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.35"),
                released=Decimal("12.65"),
                available=Decimal("72.65"),
            ),
        )
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))
        self.assertIs(ledger.step_state("build"), StepState.SETTLED)

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        snapshot = ledger.settle("a", "20")
        self.assertEqual(snapshot.released, Decimal("0.00"))
        self.assertEqual(snapshot.available, Decimal("30.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "20")
        snapshot = ledger.release("a")
        self.assertEqual(snapshot.reserved, Decimal("0.00"))
        self.assertEqual(snapshot.settled, Decimal("0.00"))
        self.assertEqual(snapshot.released, Decimal("20.00"))
        self.assertEqual(snapshot.available, Decimal("50.00"))
        self.assertIs(ledger.step_state("a"), StepState.RELEASED)

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "7.50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.51")
        self.assertEqual(ledger.snapshot().reserved, Decimal("7.50"))
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "2.50")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")
        with self.assertRaises(LedgerError):
            self.ledger.step_state("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")

    def test_failed_operations_leave_no_trace(self) -> None:
        before = self.ledger.snapshot()
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        self.assertEqual(self.ledger.snapshot(), before)
        self.assertEqual(self.ledger.audit_log, ())


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_carry_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "8")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.5")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("8.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("5.00"), Decimal("0.00")),
                ("settle", "a", Decimal("6.50"), Decimal("1.50")),
                ("release", "b", Decimal("0.00"), Decimal("5.00")),
            ],
        )
        self.assertEqual(log[1].balance.available, Decimal("7.00"))
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_snapshot_dict_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = WorkflowCostLedger("12.5")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.111")
            return ledger.snapshot().to_dict()

        self.assertEqual(run(), run())
        self.assertEqual(
            run(),
            {
                "cap": "12.50",
                "reserved": "0.00",
                "settled": "1.11",
                "released": "2.22",
                "available": "11.39",
            },
        )


if __name__ == "__main__":
    unittest.main()
