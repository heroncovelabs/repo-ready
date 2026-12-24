import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_d24a6_235 import (
    BalanceSnapshot,
    BudgetExceededError,
    DuplicateReservationError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def balances(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available)
    )


class TestRounding(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10.005")
        ledger.reserve("a", "1.005")
        snapshot = ledger.settle("a", Decimal("0.994"))
        self.assertEqual(
            snapshot.to_dict(),
            {"cap": "10.01", "reserved": "0.00", "settled": "0.99", "available": "9.02"},
        )
        self.assertEqual(ledger.released, Decimal("0.02"))

    def test_cent_sums_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
        self.assertEqual(ledger.snapshot(), balances("0.30", "0.30", "0", "0"))

    def test_ignores_caller_decimal_precision(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = WorkflowCostLedger("12345.67")
            snapshot = ledger.reserve("a", "0.01")
        self.assertEqual(snapshot, balances("12345.67", "0.01", "0", "12345.66"))

    def test_negative_zero_is_plain_zero(self) -> None:
        self.assertEqual(str(WorkflowCostLedger("-0").snapshot().cap), "0.00")


class TestSettlement(unittest.TestCase):
    def test_partial_refund_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger(100)
        ledger.reserve("a", 40)
        ledger.reserve("b", 10)
        snapshot = ledger.settle("a", "25.50")
        self.assertEqual(snapshot, balances("100", "10", "25.50", "64.50"))
        self.assertEqual(ledger.released, Decimal("14.50"))

    def test_zero_charge_releases_whole_hold(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", 0), balances("5", "0", "0", "5"))
        self.assertEqual(ledger.released, Decimal("5"))

    def test_overrun_within_available_is_charged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        self.assertEqual(ledger.settle("a", "10"), balances("10", "0", "10", "0"))
        self.assertEqual(ledger.released, Decimal("0"))


class TestRefusals(unittest.TestCase):
    def assert_unchanged(self, ledger, action, error) -> None:
        before = (ledger.snapshot(), ledger.audit_log(), ledger.released)
        with self.assertRaises(error):
            action()
        self.assertEqual((ledger.snapshot(), ledger.audit_log(), ledger.released), before)

    def test_over_budget_reservation(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        self.assert_unchanged(ledger, lambda: ledger.reserve("b", "4.01"), BudgetExceededError)
        self.assertEqual(ledger.reserve("b", "4").available, Decimal("0"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "6")
        ledger.settle("a", "6")
        self.assert_unchanged(ledger, lambda: ledger.reserve("b", "4.01"), BudgetExceededError)

    def test_over_budget_settlement_keeps_hold(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "5")
        self.assert_unchanged(ledger, lambda: ledger.settle("a", "5.01"), BudgetExceededError)
        self.assertEqual(ledger.settle("a", "5"), balances("10", "5", "5", "0"))

    def test_invalid_transitions(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assert_unchanged(ledger, lambda: ledger.settle("a", "1"), UnreservedStepError)
        ledger.reserve("a", "1")
        self.assert_unchanged(ledger, lambda: ledger.reserve("a", "1"), DuplicateReservationError)
        ledger.settle("a", "1")
        self.assert_unchanged(ledger, lambda: ledger.settle("a", "1"), UnreservedStepError)
        self.assert_unchanged(ledger, lambda: ledger.reserve("a", "1"), DuplicateReservationError)

    def test_errors_share_a_base_class(self) -> None:
        for error in (BudgetExceededError, DuplicateReservationError, UnreservedStepError):
            self.assertTrue(issubclass(error, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))

    def test_rejects_bad_amounts(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "1")
        cases = (
            ("-1", ValueError),
            ("-0.001", ValueError),
            ("NaN", ValueError),
            ("Infinity", ValueError),
            ("abc", ValueError),
            (1.0, TypeError),
            (True, TypeError),
            (None, TypeError),
        )
        for bad, error in cases:
            with self.subTest(bad=bad):
                with self.assertRaises(error):
                    WorkflowCostLedger(bad)
                self.assert_unchanged(ledger, lambda: ledger.reserve("b", bad), error)
                self.assert_unchanged(ledger, lambda: ledger.settle("a", bad), error)

    def test_rejects_non_string_step_id(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assert_unchanged(ledger, lambda: ledger.reserve(1, "1"), TypeError)
        self.assert_unchanged(ledger, lambda: ledger.settle(1, "1"), TypeError)


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[dict]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "3")
            ledger.settle("a", "2")
            return [entry.to_dict() for entry in ledger.audit_log()]

        expected = [
            {
                "sequence": 1,
                "action": "reserve",
                "step_id": "a",
                "amount": "3.00",
                "released": "0.00",
                "cap": "10.00",
                "reserved": "3.00",
                "settled": "0.00",
                "available": "7.00",
            },
            {
                "sequence": 2,
                "action": "settle",
                "step_id": "a",
                "amount": "2.00",
                "released": "1.00",
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.00",
                "available": "8.00",
            },
        ]
        self.assertEqual(run(), expected)
        self.assertEqual(run(), expected)

    def test_new_ledger_has_empty_log(self) -> None:
        self.assertEqual(WorkflowCostLedger("1").audit_log(), ())


if __name__ == "__main__":
    unittest.main()
