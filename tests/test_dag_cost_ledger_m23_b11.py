import unittest
from decimal import Decimal, localcontext

from repo_ready.dag_cost_ledger_m23_b11 import (
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def balances(cap: str, reserved: str, settled: str, available: str) -> dict[str, str]:
    return {"cap": cap, "reserved": reserved, "settled": settled, "available": available}


class TestRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = WorkflowCostLedger("10")
        self.assertEqual(ledger.reserve("a", "1.005").amount, Decimal("1.01"))
        self.assertEqual(ledger.reserve("b", "1.0049").amount, Decimal("1.00"))
        self.assertEqual(ledger.settle("a", "0.125").amount, Decimal("0.13"))
        self.assertEqual(
            ledger.snapshot().to_dict(), balances("10.00", "1.00", "0.13", "8.87")
        )

    def test_cap_rounds_down(self) -> None:
        ledger = WorkflowCostLedger("10.009")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.00"))
        with self.assertRaises(OverBudgetError):
            ledger.reserve("a", "10.01")

    def test_repeated_cents_are_exact(self) -> None:
        ledger = WorkflowCostLedger("0.30")
        for step in ("a", "b", "c"):
            ledger.reserve(step, "0.10")
            ledger.settle(step, "0.10")
        self.assertEqual(
            ledger.snapshot().to_dict(), balances("0.30", "0.00", "0.30", "0.00")
        )

    def test_ignores_caller_decimal_context(self) -> None:
        with localcontext() as context:
            context.prec = 3
            ledger = WorkflowCostLedger("12345.67")
            ledger.reserve("a", "0.01")
            self.assertEqual(ledger.snapshot().available, Decimal("12345.66"))

    def test_negative_zero_renders_unsigned(self) -> None:
        ledger = WorkflowCostLedger("-0")
        self.assertEqual(ledger.reserve("a", "-0.00").to_dict()["amount"], "0.00")
        self.assertEqual(ledger.snapshot().to_dict()["cap"], "0.00")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = WorkflowCostLedger(Decimal("100"))
        ledger.reserve("a", 40)
        entry = ledger.settle("a", "25.50")
        self.assertEqual(entry.released, Decimal("14.50"))
        self.assertEqual(ledger.released, Decimal("14.50"))
        self.assertEqual(
            ledger.snapshot().to_dict(), balances("100.00", "0.00", "25.50", "74.50")
        )

    def test_overrun_within_available_is_charged(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        entry = ledger.settle("a", "7")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(
            ledger.snapshot().to_dict(), balances("10.00", "3.00", "7.00", "0.00")
        )

    def test_overrun_past_cap_is_refused_and_hold_kept(self) -> None:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        before = ledger.snapshot()
        with self.assertRaises(OverBudgetError):
            ledger.settle("a", "7.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertEqual(len(ledger.audit_log), 2)
        self.assertEqual(ledger.settle("a", "4").sequence, 3)


class TestRefusals(unittest.TestCase):
    def test_reservation_over_budget(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "3")
        with self.assertRaises(OverBudgetError):
            ledger.reserve("b", "2.01")
        self.assertEqual(len(ledger.audit_log), 1)
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_duplicate_reservation(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(DuplicateReservationError):
            ledger.reserve("a", "1")

    def test_invalid_settlements(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(UnreservedStepError):
            ledger.settle("a", "1")
        self.assertEqual(len(ledger.audit_log), 2)

    def test_errors_share_base_class(self) -> None:
        for error in (OverBudgetError, DuplicateReservationError, UnreservedStepError):
            self.assertTrue(issubclass(error, LedgerError))
        self.assertTrue(issubclass(LedgerError, ValueError))

    def test_invalid_amounts(self) -> None:
        ledger = WorkflowCostLedger("5")
        ledger.reserve("a", "1")
        for bad in ("-0.001", -1, "abc", "NaN", "Infinity", "1e200"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    WorkflowCostLedger(bad)
                with self.assertRaises(ValueError):
                    ledger.reserve("b", bad)
                with self.assertRaises(ValueError):
                    ledger.settle("a", bad)
        self.assertEqual(len(ledger.audit_log), 1)

    def test_rejects_floats_and_bools(self) -> None:
        ledger = WorkflowCostLedger("5")
        for bad in (1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    WorkflowCostLedger(bad)
                with self.assertRaises(TypeError):
                    ledger.reserve("a", bad)

    def test_invalid_step_ids(self) -> None:
        ledger = WorkflowCostLedger("5")
        with self.assertRaises(ValueError):
            ledger.reserve("", "1")
        with self.assertRaises(TypeError):
            ledger.settle(1, "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = WorkflowCostLedger("10")
            ledger.reserve("a", "4")
            ledger.settle("a", "1.5")
            return [entry.to_dict() for entry in ledger.audit_log]

        expected = [
            {
                "sequence": 1,
                "action": "reserve",
                "step_id": "a",
                "amount": "4.00",
                "released": "0.00",
                "balance": balances("10.00", "4.00", "0.00", "6.00"),
            },
            {
                "sequence": 2,
                "action": "settle",
                "step_id": "a",
                "amount": "1.50",
                "released": "2.50",
                "balance": balances("10.00", "0.00", "1.50", "8.50"),
            },
        ]
        self.assertEqual(run(), expected)
        self.assertEqual(run(), expected)


if __name__ == "__main__":
    unittest.main()
