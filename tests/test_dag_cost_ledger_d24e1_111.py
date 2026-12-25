import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24e1_111 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("1.004"), Decimal("1.00"))
        self.assertEqual(to_cents(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_rejects_float_negative_and_non_finite(self) -> None:
        for bad in (0.1, True, "-0.01", Decimal("-1"), "NaN", "Infinity", "abc", None):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]


class TestWorkflowCostLedger(unittest.TestCase):
    def test_reserve_and_settle_track_exact_balances(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "3.333")
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("9.99"),
                settled=Decimal("0.00"),
                available=Decimal("0.01"),
            ),
        )
        for step in ("a", "b", "c"):
            ledger.settle(step, "3.33")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("9.99"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("0.01"))

    def test_partial_refund_on_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "1.255")
        self.assertEqual(snap.settled, Decimal("1.26"))
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.available, Decimal("3.74"))
        self.assertEqual(ledger.released, Decimal("2.74"))
        self.assertEqual(ledger.step_state("build"), StepState.SETTLED)
        self.assertEqual(
            [(e.action, e.amount) for e in ledger.audit_log],
            [
                ("reserve", Decimal("4.00")),
                ("settle", Decimal("1.26")),
                ("release", Decimal("2.74")),
            ],
        )

    def test_exact_settlement_emits_no_release_entry(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("build", "2.00")
        ledger.settle("build", "2.00")
        self.assertEqual([e.action for e in ledger.audit_log], ["reserve", "settle"])
        self.assertEqual(ledger.released, Decimal("0.00"))

    def test_release_returns_full_hold(self) -> None:
        ledger = WorkflowCostLedger("5.00")
        ledger.reserve("lint", "1.50")
        snap = ledger.release("lint")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.released, Decimal("1.50"))
        self.assertEqual(ledger.step_state("lint"), StepState.RELEASED)

    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.reserve("b", "3.00")
        before = ledger.snapshot()
        with self.assertRaisesRegex(LedgerError, "exceeds available budget"):
            ledger.reserve("c", "1.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 2)
        ledger.reserve("c", "1.00")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_released_remainder_becomes_available_again(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "10.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaisesRegex(LedgerError, "exceeds its hold"):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), StepState.RESERVED)

    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-0.50")

    def test_invalid_transitions_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        with self.assertRaisesRegex(LedgerError, "unreserved step"):
            ledger.settle("ghost", "1.00")
        with self.assertRaisesRegex(LedgerError, "unreserved step"):
            ledger.release("ghost")
        with self.assertRaises(LedgerError):
            ledger.step_state("ghost")

        ledger.reserve("a", "1.00")
        with self.assertRaisesRegex(LedgerError, "already reserved"):
            ledger.reserve("a", "1.00")
        ledger.settle("a", "0.50")
        with self.assertRaisesRegex(LedgerError, "in state settled"):
            ledger.settle("a", "0.50")
        with self.assertRaisesRegex(LedgerError, "in state settled"):
            ledger.release("a")
        with self.assertRaisesRegex(LedgerError, "already reserved"):
            ledger.reserve("a", "1.00")

        ledger.reserve("b", "1.00")
        ledger.release("b")
        with self.assertRaisesRegex(LedgerError, "in state released"):
            ledger.settle("b", "1.00")

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> list[tuple[int, str, str, str, dict[str, str]]]:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "12.499")
            ledger.settle("fetch", "4.10")
            ledger.release("train")
            return [
                (e.seq, e.action, e.step_id, str(e.amount), e.snapshot.as_dict())
                for e in ledger.audit_log
            ]

        first = run()
        self.assertEqual(first, run())
        self.assertEqual([entry[0] for entry in first], [1, 2, 3, 4, 5])
        self.assertEqual(
            first[-1],
            (
                5,
                "release",
                "train",
                "12.50",
                {"cap": "20.00", "reserved": "0.00", "settled": "4.10", "available": "15.90"},
            ),
        )
        self.assertEqual(first[2][1:4], ("settle", "fetch", "4.10"))
        self.assertEqual(first[3][1:4], ("release", "fetch", "0.90"))


if __name__ == "__main__":
    unittest.main()
