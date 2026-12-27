import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o9a_180 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        entry = ledger.reserve("build", "1.235")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        self.assertEqual(entry.amount, Decimal("1.24"))
        self.assertEqual(ledger.snapshot().available, Decimal("8.77"))

    def test_repeated_small_charges_sum_exactly(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.1")
            ledger.settle(step, "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)  # type: ignore[arg-type]
        ledger = WorkflowCostLedger(10)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)  # type: ignore[arg-type]

    def test_rejects_invalid_and_non_finite_strings(self) -> None:
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                WorkflowCostLedger(bad)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("train", "40.00")
        entry = ledger.settle("train", "27.55")
        self.assertEqual(entry.amount, Decimal("27.55"))
        self.assertEqual(entry.released, Decimal("12.45"))
        self.assertEqual(ledger.released, Decimal("12.45"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.55"),
                available=Decimal("72.45"),
            ),
        )
        self.assertEqual(ledger.step_state("train"), "settled")

    def test_zero_charge_refunds_entire_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("lint", "2")
        entry = ledger.settle("lint", "0")
        self.assertEqual(entry.released, Decimal("2.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("5.00"))

    def test_release_cancels_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("deploy", "3")
        entry = ledger.release("deploy")
        self.assertEqual(entry.released, Decimal("3.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.00"))
        self.assertEqual(ledger.step_state("deploy"), "released")

    def test_settle_above_hold_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("train", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("train", "10.01")
        self.assertEqual(ledger.step_state("train"), "reserved")


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        before = ledger.snapshot()
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.reserve("b", "4")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "7")
        ledger.reserve("b", "3")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", Decimal("-1"))

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_closed_steps_cannot_be_settled_or_released(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        ledger.reserve("b", "2")
        ledger.release("b")
        for step in ("a", "b"):
            with self.subTest(step=step):
                with self.assertRaises(LedgerError):
                    ledger.settle(step, "1")
                with self.assertRaises(LedgerError):
                    ledger.release(step)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_with_snapshots(self) -> None:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("a", "5")
        ledger.reserve("b", "8")
        ledger.settle("a", "4.50")
        ledger.release("b")
        log = ledger.audit_log
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")],
        )
        self.assertEqual(
            log[2],
            AuditEntry(
                seq=3,
                action="settle",
                step_id="a",
                amount=Decimal("4.50"),
                released=Decimal("0.50"),
                snapshot=BalanceSnapshot(
                    cap=Decimal("20.00"),
                    reserved=Decimal("8.00"),
                    settled=Decimal("4.50"),
                    available=Decimal("7.50"),
                ),
            ),
        )
        self.assertEqual(
            log[-1].snapshot.as_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "4.50", "available": "15.50"},
        )

    def test_same_operations_produce_identical_logs(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = WorkflowCostLedger("9.99")
            ledger.reserve("x", "3.333")
            ledger.settle("x", "1.115")
            return ledger.audit_log

        self.assertEqual(run(), run())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)
        self.assertEqual(len(ledger.audit_log), 1)


if __name__ == "__main__":
    unittest.main()
