import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_m23_b11 import (
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    InvalidTransitionError,
    LedgerError,
    StepState,
    to_cents,
)


def balance(cap: str, reserved: str, settled: str, released: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


class TestCentRounding(unittest.TestCase):
    def test_rounds_half_up_to_whole_cents(self) -> None:
        self.assertEqual(to_cents("0.005"), Decimal("0.01"))
        self.assertEqual(to_cents("0.004"), Decimal("0.00"))
        self.assertEqual(to_cents("1.235"), Decimal("1.24"))
        self.assertEqual(to_cents(3), Decimal("3.00"))
        self.assertEqual(str(to_cents(Decimal("2.5"))), "2.50")

    def test_no_binary_drift_across_many_small_charges(self) -> None:
        ledger = CostLedger("1.00")
        for i in range(10):
            ledger.reserve(f"s{i}", "0.10")
            ledger.settle(f"s{i}", "0.1")
        snap = ledger.snapshot()
        self.assertEqual(snap.settled, Decimal("1.00"))
        self.assertEqual(snap.available, Decimal("0.00"))

    def test_rejects_floats_and_garbage(self) -> None:
        for bad in (0.1, True, None, "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(LedgerError):
                to_cents(bad)  # type: ignore[arg-type]


class TestReserveAndSettle(unittest.TestCase):
    def test_partial_refund_on_settlement_releases_remainder(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("plan", "4.00")
        snap = ledger.settle("plan", "2.755")
        self.assertEqual(snap, balance("10.00", "0.00", "2.76", "1.24", "7.24"))
        self.assertIs(ledger.step_state("plan"), StepState.SETTLED)

    def test_full_charge_and_zero_charge(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "2")
        ledger.reserve("b", "3")
        ledger.settle("a", "2")
        snap = ledger.settle("b", "0")
        self.assertEqual(snap, balance("5.00", "0.00", "2.00", "3.00", "3.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("skip", "1.50")
        snap = ledger.release("skip")
        self.assertEqual(snap, balance("5.00", "0.00", "0.00", "1.50", "5.00"))
        self.assertIs(ledger.step_state("skip"), StepState.RELEASED)

    def test_released_funds_can_be_reserved_again(self) -> None:
        ledger = CostLedger("3.00")
        ledger.reserve("a", "3.00")
        ledger.settle("a", "1.00")
        snap = ledger.reserve("b", "2.00")
        self.assertEqual(snap.available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused_without_side_effects(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        before = ledger.snapshot()
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "4.01")
        self.assertEqual(ledger.snapshot(), before)
        self.assertIsNone(ledger.step_state("b"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "6.00")
        self.assertEqual(ledger.reserve("b", "4.00").available, Decimal("0.00"))

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("1.00")
        ledger.reserve("a", "1.00")
        ledger.settle("a", "0.60")
        with self.assertRaises(BudgetExceededError):
            ledger.reserve("b", "0.41")

    def test_charge_above_hold_is_refused(self) -> None:
        ledger = CostLedger("10.00")
        ledger.reserve("a", "1.00")
        with self.assertRaises(BudgetExceededError):
            ledger.settle("a", "1.01")
        self.assertIs(ledger.step_state("a"), StepState.RESERVED)


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("5")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.reserve("a", "1")

    def test_settling_or_releasing_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("5")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("ghost", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("a", "1")
        with self.assertRaises(InvalidTransitionError):
            ledger.release("a")
        ledger.reserve("b", "1")
        ledger.release("b")
        with self.assertRaises(InvalidTransitionError):
            ledger.settle("b", "0")

    def test_blank_step_id_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("5").reserve("  ", "1")


class TestAuditLog(unittest.TestCase):
    def test_entries_are_ordered_and_deterministic(self) -> None:
        def run() -> list[dict[str, object]]:
            ledger = CostLedger("10")
            ledger.reserve("fetch", "3")
            ledger.reserve("build", "5")
            ledger.settle("fetch", "1.25")
            ledger.release("build")
            return [entry.as_dict() for entry in ledger.audit_log]

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e["seq"] for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e["action"], e["step_id"], e["amount"]) for e in log],
            [
                ("reserve", "fetch", "3.00"),
                ("reserve", "build", "5.00"),
                ("settle", "fetch", "1.25"),
                ("release", "build", "5.00"),
            ],
        )
        self.assertEqual(
            log[-1]["balance"],
            {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "1.25",
                "released": "6.75",
                "available": "8.75",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = CostLedger("1")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
