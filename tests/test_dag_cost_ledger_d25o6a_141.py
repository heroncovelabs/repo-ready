import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o6a_141 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("plan", "0.125")
        ledger.reserve("build", Decimal("0.334"))
        snap = ledger.snapshot()
        self.assertEqual(snap.cap, Decimal("10.01"))
        self.assertEqual(snap.reserved, Decimal("0.46"))
        self.assertEqual(snap.available, Decimal("9.55"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1")
        for index in range(10):
            step = f"step-{index}"
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_int_inputs_are_accepted(self) -> None:
        ledger = WorkflowCostLedger(5)
        ledger.reserve("a", 2)
        self.assertEqual(ledger.snapshot().available, Decimal("3.00"))

    def test_float_inputs_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(1.5)
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_non_numeric_and_non_finite_rejected(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                ledger.reserve("a", bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("fetch", "40.00")
        snap = ledger.settle("fetch", "27.35")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.settled, Decimal("27.35"))
        self.assertEqual(snap.released, Decimal("12.65"))
        self.assertEqual(snap.available, Decimal("72.65"))
        self.assertEqual(ledger.audit_log[-1].released, Decimal("12.65"))

    def test_zero_settlement_refunds_full_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        snap = ledger.settle("a", "0")
        self.assertEqual(snap.settled, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("4.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_release_frees_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        snap = ledger.release("a")
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("6.00"))
        self.assertEqual(snap.available, Decimal("10.00"))

    def test_settlement_above_hold_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "3")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "3.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "6")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        ledger.reserve("b", "4")

    def test_rounding_cannot_sneak_past_cap(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")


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
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserving_closed_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_invalid_step_id_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("", "1")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_snapshot_to_dict_is_stable(self) -> None:
        ledger = WorkflowCostLedger("25")
        ledger.reserve("a", "10.5")
        self.assertEqual(
            ledger.snapshot().to_dict(),
            {
                "cap": "25.00",
                "reserved": "10.50",
                "settled": "0.00",
                "released": "0.00",
                "available": "14.50",
            },
        )

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("a", "5")
            ledger.reserve("b", "7")
            ledger.settle("a", "4.25")
            ledger.release("b")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "a", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "b", Decimal("7.00"), Decimal("0.00")),
                ("settle", "a", Decimal("4.25"), Decimal("0.75")),
                ("release", "b", Decimal("0.00"), Decimal("7.00")),
            ],
        )
        self.assertEqual(
            log[-1].snapshot,
            BalanceSnapshot(
                cap=Decimal("20.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("4.25"),
                released=Decimal("7.75"),
                available=Decimal("15.75"),
            ),
        )

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)

    def test_failed_operations_are_not_logged(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.audit_log, ())


if __name__ == "__main__":
    unittest.main()
