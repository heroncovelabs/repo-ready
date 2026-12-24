import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d24a6_198 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    LedgerError,
)


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = CostLedger("10.005")
        self.assertEqual(ledger.snapshot().cap, Decimal("10.01"))
        self.assertEqual(ledger.reserve("a", "0.125"), Decimal("0.13"))
        self.assertEqual(ledger.reserve("b", Decimal("0.124")), Decimal("0.12"))
        self.assertEqual(ledger.snapshot().reserved, Decimal("0.25"))

    def test_repeated_tenths_stay_exact(self) -> None:
        ledger = CostLedger("1")
        for index in range(10):
            ledger.reserve(f"s{index}", "0.1")
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.reserved, Decimal("1.00"))
        self.assertEqual(snapshot.available, Decimal("0.00"))

    def test_float_amounts_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            CostLedger(10.0)
        ledger = CostLedger("10")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("build", "40")
        self.assertEqual(ledger.settle("build", "25.55"), Decimal("14.45"))
        self.assertEqual(
            ledger.snapshot(),
            BalanceSnapshot(
                cap=Decimal("100.00"),
                reserved=Decimal("0.00"),
                settled=Decimal("25.55"),
                released=Decimal("14.45"),
                available=Decimal("74.45"),
            ),
        )

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        self.assertEqual(ledger.settle("a", "10"), Decimal("0.00"))
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.50")
        self.assertEqual(ledger.release("a"), Decimal("3.50"))
        snapshot = ledger.snapshot()
        self.assertEqual(snapshot.released, Decimal("3.50"))
        self.assertEqual(snapshot.available, Decimal("10.00"))

    def test_released_budget_can_be_reserved_again(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("30.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_settled_charges_count_against_cap(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "50")
        ledger.settle("a", "50")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "0.01")

    def test_settling_above_hold_is_refused(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "10")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "10.01")
        self.assertEqual(ledger.snapshot().reserved, Decimal("10.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_are_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_invalid_and_non_finite_amounts_are_rejected(self) -> None:
        ledger = CostLedger("10")
        for bad in ("abc", "NaN", "Infinity"):
            with self.assertRaises(LedgerError):
                ledger.reserve(bad, bad)

    def test_duplicate_reservation_is_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserving_a_closed_step_is_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_is_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaisesRegex(LedgerError, "not reserved"):
            ledger.settle("ghost", "1")
        with self.assertRaisesRegex(LedgerError, "not reserved"):
            ledger.release("ghost")

    def test_double_settlement_and_release_after_settle_are_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "5")
        ledger.settle("a", "2")
        with self.assertRaisesRegex(LedgerError, "already closed"):
            ledger.settle("a", "2")
        with self.assertRaisesRegex(LedgerError, "already closed"):
            ledger.release("a")


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_audit_log_is_ordered_and_complete(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("fetch", "20")
        ledger.reserve("build", "30")
        ledger.settle("fetch", "12.34")
        ledger.release("build")
        D = Decimal
        self.assertEqual(
            ledger.audit_log,
            (
                AuditEntry(1, "reserve", "fetch", D("20.00"), D("0.00"), D("80.00")),
                AuditEntry(2, "reserve", "build", D("30.00"), D("0.00"), D("50.00")),
                AuditEntry(3, "settle", "fetch", D("12.34"), D("7.66"), D("57.66")),
                AuditEntry(4, "release", "build", D("0.00"), D("30.00"), D("87.66")),
            ),
        )

    def test_snapshots_are_deterministic(self) -> None:
        def run() -> CostLedger:
            ledger = CostLedger("25")
            ledger.reserve("x", "10.10")
            ledger.reserve("y", "5")
            ledger.settle("x", "7.07")
            return ledger

        first, second = run(), run()
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(first.audit_log, second.audit_log)
        self.assertEqual(
            first.snapshot().as_dict(),
            {
                "cap": "25.00",
                "reserved": "5.00",
                "settled": "7.07",
                "released": "3.03",
                "available": "12.93",
            },
        )

    def test_audit_log_is_read_only_copy(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        log = ledger.audit_log
        self.assertIsInstance(log, tuple)
        ledger.reserve("b", "1")
        self.assertEqual(len(log), 1)


if __name__ == "__main__":
    unittest.main()
