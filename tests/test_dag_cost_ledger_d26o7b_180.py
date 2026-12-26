import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7b_180 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_exact_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("2.675"), Decimal("2.68"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(to_cents(Decimal("1.1")), Decimal("1.10"))

    def test_rejects_floats_bools_and_non_numbers(self) -> None:
        for value in (0.1, True, None, "abc", "NaN", "Infinity", [1]):
            with self.subTest(value=value), self.assertRaises(LedgerError):
                to_cents(value)

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            to_cents("-0.01")


class TestWorkflowCostLedger(unittest.TestCase):
    def test_cent_rounding_keeps_totals_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for step in ("a", "b", "c"):
            self.assertEqual(ledger.reserve(step, "0.333"), Decimal("0.33"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.99"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.01"))

    def test_settlement_releases_partial_refund(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        remainder = ledger.settle("build", "27.455")
        self.assertEqual(remainder, Decimal("12.54"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("27.46"),
                released=Decimal("12.54"),
                available=Decimal("72.54"),
            ),
        )
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("x", "10")
        self.assertEqual(ledger.settle("x", "10"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("lint", "20")
        self.assertEqual(ledger.release("lint"), Decimal("20.00"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.00"))
        self.assertEqual(snap.released, Decimal("20.00"))
        self.assertEqual(snap.available, Decimal("50.00"))

    def test_over_budget_reservation_is_refused(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        ledger.settle("a", "4.00")
        ledger.reserve("b", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")
        self.assertIsNone(ledger.step_state("c"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        self.assertEqual(len(ledger.audit_log), 3)

    def test_reservation_up_to_cap_after_rounding_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("5")
        self.assertEqual(ledger.reserve("a", "5.004"), Decimal("5.00"))
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("5").reserve("a", "5.005")

    def test_rejects_negative_amounts(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-1")
        ledger.reserve("b", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "-0.50")
        self.assertEqual(ledger.step_state("b"), "reserved")

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_invalid_transitions_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")
        ledger.reserve("a", "2")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")
        self.assertEqual(
            [entry.action for entry in ledger.audit_log],
            ["reserve", "settle", "reserve", "release"],
        )

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("build", "8")
            ledger.settle("fetch", "3.50")
            ledger.release("build")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        log = first.audit_log
        self.assertEqual([entry.sequence for entry in log], [1, 2, 3, 4])
        self.assertEqual(
            [(entry.action, entry.step_id, entry.amount, entry.released) for entry in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "build", Decimal("8.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.50"), Decimal("1.50")),
                ("release", "build", Decimal("0.00"), Decimal("8.00")),
            ],
        )
        self.assertEqual(
            log[2].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "8.00",
                "settled": "3.50",
                "released": "1.50",
                "available": "8.50",
            },
        )
        self.assertEqual(log[-1].balance, first.snapshot())
        self.assertEqual(first.snapshot().available, Decimal("16.50"))


if __name__ == "__main__":
    unittest.main()
