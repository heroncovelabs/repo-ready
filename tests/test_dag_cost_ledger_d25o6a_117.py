import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_117 import (
    BalanceSnapshot,
    CostLedgerError,
    WorkflowCostLedger,
)


def snap(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "0.125")
        ledger.reserve("b", Decimal("0.3349"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "0.46", "0.00", "0.00", "9.55"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            ledger.reserve(f"step-{index}", "0.10")
            ledger.settle(f"step-{index}", "0.1")
        self.assertEqual(ledger.snapshot(), snap("1.00", "0.00", "1.00", "0.00", "0.00"))

    def test_snapshot_values_are_decimal(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 2)
        for value in vars(ledger.snapshot()).values():
            self.assertIsInstance(value, Decimal)

    def test_float_amounts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        result = ledger.settle("build", "27.35")
        self.assertEqual(result, snap("100.00", "0.00", "27.35", "12.65", "72.65"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.settle("a", "10"), snap("10.00", "0.00", "10.00", "0.00", "0.00"))

    def test_zero_settlement_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", "0"), snap("10.00", "0.00", "0.00", "3.00", "10.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2.50")
        self.assertEqual(ledger.release("a"), snap("10.00", "0.00", "0.00", "2.50", "10.00"))
        self.assertEqual(ledger.step_state("a"), "released")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaisesRegex(CostLedgerError, "exceeds available budget 20.00"):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "0.00", "20.00"))
        self.assertIsNone(ledger.step_state("b"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("b", "2.01")

    def test_reservation_up_to_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "9.999")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_refused(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "5")
        with self.assertRaisesRegex(CostLedgerError, "exceeds its hold"):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("100")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(CostLedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "5")
        with self.assertRaises(CostLedgerError):
            self.ledger.settle("a", "-1")

    def test_invalid_decimal_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            self.ledger.reserve("a", "abc")
        with self.assertRaises(CostLedgerError):
            self.ledger.reserve("a", "NaN")
        with self.assertRaises(CostLedgerError):
            self.ledger.reserve("a", "Infinity")

    def test_empty_step_id_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            self.ledger.reserve("", "1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "5")
        with self.assertRaisesRegex(CostLedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "5")
        with self.assertRaisesRegex(CostLedgerError, "already has a reservation"):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaisesRegex(CostLedgerError, "unreserved step 'ghost'"):
            self.ledger.settle("ghost", "1")
        with self.assertRaisesRegex(CostLedgerError, "unreserved step 'ghost'"):
            self.ledger.release("ghost")

    def test_closed_step_cannot_transition_again(self) -> None:
        self.ledger.reserve("a", "5")
        self.ledger.settle("a", "3")
        with self.assertRaisesRegex(CostLedgerError, "already settled"):
            self.ledger.settle("a", "1")
        with self.assertRaisesRegex(CostLedgerError, "already settled"):
            self.ledger.release("a")
        self.ledger.reserve("b", "5")
        self.ledger.release("b")
        with self.assertRaisesRegex(CostLedgerError, "already released"):
            self.ledger.settle("b", "1")

    def test_failed_operations_leave_no_audit_entries(self) -> None:
        with self.assertRaises(CostLedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(CostLedgerError):
            self.ledger.reserve("a", "101")
        self.assertEqual(self.ledger.audit_log, ())


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "4.50")
        ledger.release("build")
        entries = [entry.as_dict() for entry in ledger.audit_log]
        self.assertEqual(
            [(e["sequence"], e["action"], e["step_id"], e["amount"]) for e in entries],
            [
                (1, "reserve", "fetch", "5.00"),
                (2, "reserve", "build", "10.00"),
                (3, "settle", "fetch", "4.50"),
                (4, "release", "fetch", "0.50"),
                (5, "release", "build", "10.00"),
            ],
        )
        self.assertEqual(
            entries[1]["snapshot"],
            {"cap": "20.00", "reserved": "15.00", "settled": "0.00", "released": "0.00", "available": "5.00"},
        )
        self.assertEqual(
            entries[-1]["snapshot"],
            {"cap": "20.00", "reserved": "0.00", "settled": "4.50", "released": "10.50", "available": "15.50"},
        )

    def test_identical_operations_produce_identical_logs(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.005")
            return [entry.as_dict() for entry in ledger.audit_log]

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        log = ledger.audit_log
        ledger.reserve("b", "1")
        self.assertEqual(len(log), 1)
        self.assertEqual(len(ledger.audit_log), 2)


if __name__ == "__main__":
    unittest.main()
