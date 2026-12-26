import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_165 import (
    BalanceSnapshot,
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        state = ledger.reserve("a", "0.125")
        self.assertEqual(state.hold, Decimal("0.13"))
        ledger.settle("a", "0.1149")
        self.assertEqual(ledger.step("a").charged, Decimal("0.11"))

    def test_repeated_small_amounts_are_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        with self.assertRaises(ValueError):
            WorkflowCostLedger("abc")
        with self.assertRaises(ValueError):
            WorkflowCostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        state = ledger.settle("build", "27.35")
        self.assertEqual(state.status, "settled")
        self.assertEqual(state.released, Decimal("12.65"))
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

    def test_full_charge_has_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        ledger.settle("a", "5")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])

    def test_released_funds_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.available, Decimal("0.00"))

    def test_release_cancels_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        state = ledger.release("a")
        self.assertEqual(state.status, "released")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("7.50"))
        self.assertEqual(snap.available, Decimal("10.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.available, Decimal("20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")

    def test_settlement_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.step("a").status, "reserved")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkflowCostLedger("-1")
        with self.assertRaises(ValueError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(ValueError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "5")
        self.ledger.settle("a", "5")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("ghost", "1")

    def test_double_settle_and_release_after_settle_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.release("a")

    def test_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.release("a")
        with self.assertRaises(InvalidTransitionError):
            self.ledger.settle("a", "1")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.ledger.reserve("", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "10")
        ledger.reserve("b", "5")
        ledger.settle("a", "6.25")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4, 5])
        self.assertEqual(
            [(e.action, e.step_id, e.amount) for e in log],
            [
                ("reserve", "a", Decimal("10.00")),
                ("reserve", "b", Decimal("5.00")),
                ("settle", "a", Decimal("6.25")),
                ("release_remainder", "a", Decimal("3.75")),
                ("release", "b", Decimal("5.00")),
            ],
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {
                "cap": "20.00",
                "reserved": "0.00",
                "settled": "6.25",
                "released": "8.75",
                "available": "13.75",
            },
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> tuple:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.005")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
