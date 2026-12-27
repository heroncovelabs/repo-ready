import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d27o10c_042 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_exact_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "0.005"), Decimal("0.01"))
        self.assertEqual(ledger.reserve("b", Decimal("1.234")), Decimal("1.23"))
        self.assertEqual(ledger.reserve("c", 2), Decimal("2.00"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("3.24"))
        self.assertEqual(ledger.snapshot().available, Decimal("6.76"))

    def test_repeated_small_charges_stay_exact(self) -> None:
        ledger = WorkflowCostLedger("1.00")
        for index in range(10):
            step = f"s{index}"
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.settled, Decimal("1.00"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkflowCostLedger(10.0)
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger("100")
        ledger.reserve("build", "40.00")
        remainder = ledger.settle("build", "25.555")
        self.assertEqual(remainder, Decimal("14.44"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.56"),
                released=Decimal("14.44"),
                available=Decimal("74.44"),
            ),
        )

    def test_exact_settlement_releases_nothing(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual([entry.action for entry in ledger.audit_log], ["reserve", "settle"])

    def test_release_returns_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "7.50")
        self.assertEqual(ledger.release("a"), Decimal("7.50"))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.released, Decimal("7.50"))
        self.assertEqual(snapshot.available, Decimal("10.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_up_to_cap_is_allowed(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20.004")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = WorkflowCostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            WorkflowCostLedger("-1")
        ledger = WorkflowCostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_non_finite_and_malformed_amounts_are_rejected(self) -> None:
        ledger = WorkflowCostLedger("10")
        for value in ("NaN", "Infinity", "abc"):
            with self.subTest(value=value), self.assertRaises(LedgerError):
                ledger.reserve("a", value)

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

    def test_settled_or_released_step_cannot_transition_again(self) -> None:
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
        ledger.reserve("fetch", "5")
        ledger.reserve("build", "10")
        ledger.settle("fetch", "3.25")
        ledger.release("build")
        log = ledger.audit_log
        self.assertEqual(
            [(e.seq, e.action, e.step_id, e.amount) for e in log],
            [
                (1, "reserve", "fetch", Decimal("5.00")),
                (2, "reserve", "build", Decimal("10.00")),
                (3, "settle", "fetch", Decimal("3.25")),
                (4, "release", "fetch", Decimal("1.75")),
                (5, "release", "build", Decimal("10.00")),
            ],
        )
        self.assertEqual(
            log[2].balance.as_dict(),
            {
                "cap": "20.00",
                "reserved": "10.00",
                "settled": "3.25",
                "released": "1.75",
                "available": "6.75",
            },
        )
        self.assertEqual(log[-1].balance, ledger.snapshot())

    def test_same_operations_give_identical_results(self) -> None:
        def run() -> WorkflowCostLedger:
            ledger = WorkflowCostLedger("12.34")
            ledger.reserve("a", "4.567")
            ledger.settle("a", "1.111")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(first.snapshot().as_dict(), second.snapshot().as_dict())

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
