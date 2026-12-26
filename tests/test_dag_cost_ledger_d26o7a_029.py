import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.dag_cost_ledger_d26o7a_029 import (
    BudgetExceededError,
    CostLedger,
    CostLedgerError,
    InvalidTransitionError,
    to_cents,
)


class TestToCents(unittest.TestCase):
    def test_rounds_half_up_to_cents(self) -> None:
        self.assertEqual(to_cents("0.005", "x"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004", "x"), Decimal("0.00"))
        self.assertEqual(to_cents("1.005", "x"), Decimal("1.01"))
        self.assertEqual(to_cents(3, "x"), Decimal("3.00"))

    def test_rejects_float_bool_and_other_types(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(bad=bad), self.assertRaises(CostLedgerError):
                to_cents(bad, "x")

    def test_rejects_unparsable_and_non_finite(self) -> None:
        for bad in ("abc", "", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(CostLedgerError):
                to_cents(bad, "x")


class TestCostLedgerBasics(unittest.TestCase):
    def test_initial_snapshot(self) -> None:
        ledger = CostLedger("10")
        snap = ledger.snapshot()
        self.assertEqual(snap.cap_usd, Decimal("10.00"))
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("0.00"))
        self.assertEqual(snap.available_usd, Decimal("10.00"))
        self.assertEqual(
            snap.as_dict(),
            {
                "cap_usd": "10.00",
                "reserved_usd": "0.00",
                "settled_usd": "0.00",
                "available_usd": "10.00",
            },
        )

    def test_reserve_then_settle_with_partial_refund(self) -> None:
        ledger = CostLedger("10.00")
        self.assertEqual(ledger.reserve("fetch", "4.00"), Decimal("4.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("6.00"))
        released = ledger.settle("fetch", "2.50")
        self.assertEqual(released, Decimal("1.50"))
        snap = ledger.snapshot()
        self.assertEqual(snap.reserved_usd, Decimal("0.00"))
        self.assertEqual(snap.settled_usd, Decimal("2.50"))
        self.assertEqual(snap.available_usd, Decimal("7.50"))

    def test_settle_at_full_hold_releases_nothing(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "5")
        self.assertEqual(ledger.settle("a", "5"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settle_zero_releases_whole_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "3")
        self.assertEqual(ledger.settle("a", 0), Decimal("3.00"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("5.00"))

    def test_exact_cent_rounding_on_reserve_and_settle(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "0.345")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("0.35"))
        self.assertEqual(ledger.settle("a", "0.335"), Decimal("0.01"))
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("0.34"))
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.66"))

    def test_step_id_is_stripped(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("  a  ", "1")
        self.assertEqual(ledger.audit_log[0].step_id, "a")
        self.assertEqual(ledger.settle("a", "1"), Decimal("0.00"))

    def test_zero_cap_is_allowed(self) -> None:
        ledger = CostLedger(0)
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_over_cap_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "3.01")
        self.assertNotIn("b", [e.step_id for e in ledger.audit_log])
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("7.00"))

    def test_reservation_exactly_available_allowed(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "7")
        ledger.reserve("b", "3")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "2.01")
        ledger.reserve("b", "2")
        self.assertEqual(ledger.snapshot().available_usd, Decimal("0.00"))

    def test_settlement_above_hold_refused(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "2.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("2.00"))
        self.assertEqual(ledger.audit_log[-1].action, "reserve")


class TestInvalidInputsAndTransitions(unittest.TestCase):
    def test_negative_cap_rejected(self) -> None:
        with self.assertRaises(CostLedgerError):
            CostLedger("-0.01")

    def test_negative_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "-1")

    def test_zero_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", "0.004")

    def test_negative_settlement_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(CostLedgerError):
            ledger.settle("a", "-0.01")
        self.assertEqual(ledger.snapshot().reserved_usd, Decimal("1.00"))

    def test_float_amounts_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(CostLedgerError):
            ledger.reserve("a", 1.0)
        with self.assertRaises(CostLedgerError):
            CostLedger(10.0)

    def test_blank_step_id_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(CostLedgerError):
                ledger.reserve(bad, "1")  # type: ignore[arg-type]

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_reserving_settled_step_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")

    def test_double_settlement_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        self.assertEqual(ledger.snapshot().settled_usd, Decimal("1.00"))

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(BudgetExceededError, ValueError))
        self.assertTrue(issubclass(InvalidTransitionError, ValueError))


class TestAuditLog(unittest.TestCase):
    def test_ordered_entries_and_fields(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "1.25")
        log = ledger.audit_log
        self.assertEqual([e.sequence for e in log], [1, 2, 3])
        self.assertEqual([e.action for e in log], ["reserve", "reserve", "settle"])
        self.assertEqual(log[0].amount_usd, Decimal("4.00"))
        self.assertEqual(log[0].available_usd, Decimal("6.00"))
        self.assertEqual(log[2].step_id, "a")
        self.assertEqual(log[2].amount_usd, Decimal("1.25"))
        self.assertEqual(log[2].released_usd, Decimal("2.75"))
        self.assertEqual(log[2].available_usd, Decimal("5.75"))

    def test_rejected_operations_not_logged(self) -> None:
        ledger = CostLedger("1")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("a", "2")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "0")
        self.assertEqual(ledger.audit_log, ())

    def test_audit_entry_is_frozen(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "1")
        with self.assertRaises(FrozenInstanceError):
            ledger.audit_log[0].action = "x"  # type: ignore[misc]

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> dict[str, str]:
            ledger = CostLedger("20")
            ledger.reserve("a", "5.555")
            ledger.settle("a", "3.333")
            return ledger.snapshot().as_dict()

        self.assertEqual(run(), run())
        self.assertEqual(run()["available_usd"], "16.67")


if __name__ == "__main__":
    unittest.main()
