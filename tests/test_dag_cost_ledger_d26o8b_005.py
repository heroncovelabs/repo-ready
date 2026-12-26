import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o8b_005 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents(Decimal("1.235")), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))

    def test_sums_exactly_without_float_drift(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved, Decimal("0.30"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_float_and_garbage(self) -> None:
        for bad in (0.1, "abc", "NaN", "Infinity", True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(LedgerError):
                    to_cents(bad)  # type: ignore[arg-type]


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        snap = ledger.settle("build", "2.555")
        self.assertEqual(
            snap,
            BalanceSnapshot(
                cap=Decimal("10.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("2.56"),
                available=Decimal("7.44"),
            ),
        )
        self.assertEqual(ledger.released_usd, Decimal("1.44"))
        self.assertEqual(ledger.audit_log()[-1].released, Decimal("1.44"))
        self.assertEqual(ledger.step_state("build"), "settled")

    def test_settle_full_hold_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "5")
        ledger.settle("s", "5")
        self.assertEqual(ledger.released_usd, Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("s", "3")
        snap = ledger.release("s")
        self.assertEqual(snap.available, Decimal("5.00"))
        self.assertEqual(ledger.released_usd, Decimal("3.00"))
        self.assertEqual(ledger.step_state("s"), "released")


class TestOverBudget(unittest.TestCase):
    def test_refuses_reservation_past_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "6.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("6.00"))
        self.assertEqual(len(ledger.audit_log()), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "8.00")
        ledger.settle("a", "7.00")
        ledger.reserve("b", "3.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "0.01")

    def test_refuses_charge_above_hold(self) -> None:
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("a", "2.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.step_state("a"), "reserved")


class TestInvalidTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = WorkflowCostLedger("10.00")

    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "-0.01")
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.reserve("a", "1")

    def test_settle_unreserved_step_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            self.ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        self.ledger.reserve("a", "1")
        self.ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            self.ledger.settle("a", "1")
        self.ledger.reserve("b", "1")
        self.ledger.release("b")
        with self.assertRaises(LedgerError):
            self.ledger.settle("b", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "3.333")
            ledger.release("train")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log(), second.audit_log())
        log = first.audit_log()
        self.assertEqual([e.seq for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id) for e in log],
            [("reserve", "fetch"), ("reserve", "train"), ("settle", "fetch"), ("release", "train")],
        )
        self.assertEqual(
            log[-1].balance.to_dict(),
            {"cap": "20.00", "reserved": "0.00", "settled": "3.33", "available": "16.67"},
        )


if __name__ == "__main__":
    unittest.main()
