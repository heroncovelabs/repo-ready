import unittest
from decimal import Decimal

from repo_ready.dag_cost_ledger_d25o2_117 import (
    AuditEntry,
    BalanceSnapshot,
    CostLedger,
    LedgerError,
)


def snap(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


class TestCentRounding(unittest.TestCase):
    def test_amounts_round_half_up_to_cents(self) -> None:
        ledger = CostLedger("10.005")
        entry = ledger.reserve("a", "1.235")
        self.assertEqual(entry.amount, Decimal("1.24"))
        self.assertEqual(ledger.snapshot(), snap("10.01", "1.24", "0.00", "8.77"))
        self.assertEqual(str(ledger.snapshot().cap), "10.01")

    def test_sums_stay_exact(self) -> None:
        ledger = CostLedger("0.30")
        ledger.reserve("a", "0.10")
        ledger.reserve("b", "0.20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))
        ledger.settle("a", "0.10")
        ledger.settle("b", "0.20")
        self.assertEqual(ledger.snapshot(), snap("0.30", "0.00", "0.30", "0.00"))

    def test_rejects_float_and_bool(self) -> None:
        with self.assertRaises(TypeError):
            CostLedger(1.5)
        ledger = CostLedger("5")
        with self.assertRaises(TypeError):
            ledger.reserve("a", 0.1)
        with self.assertRaises(TypeError):
            ledger.reserve("a", True)

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("abc")
        with self.assertRaises(LedgerError):
            CostLedger("Infinity")


class TestSettlement(unittest.TestCase):
    def test_partial_settlement_releases_remainder(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("build", "40.00")
        entry = ledger.settle("build", "27.35")
        self.assertEqual(entry.amount, Decimal("27.35"))
        self.assertEqual(entry.released, Decimal("12.65"))
        self.assertEqual(ledger.snapshot(), snap("100.00", "0.00", "27.35", "72.65"))

    def test_full_settlement_releases_nothing(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        entry = ledger.settle("a", "10")
        self.assertEqual(entry.released, Decimal("0.00"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "10.00", "0.00"))

    def test_released_remainder_can_be_reserved_again(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "10")
        ledger.settle("a", "4")
        ledger.reserve("b", "6")
        self.assertEqual(ledger.snapshot(), snap("10.00", "6.00", "4.00", "0.00"))

    def test_release_returns_whole_hold(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "3.50")
        entry = ledger.release("a")
        self.assertEqual(entry.amount, Decimal("0.00"))
        self.assertEqual(entry.released, Decimal("3.50"))
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))

    def test_settle_above_hold_is_rejected(self) -> None:
        ledger = CostLedger("100")
        ledger.reserve("a", "5.00")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "5.01")
        self.assertEqual(ledger.snapshot(), snap("100.00", "5.00", "0.00", "95.00"))


class TestOverBudget(unittest.TestCase):
    def test_reservation_past_cap_is_refused(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "30")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "20.01")
        self.assertEqual(ledger.snapshot(), snap("50.00", "30.00", "0.00", "20.00"))
        self.assertEqual(len(ledger.audit_log), 1)

    def test_reservation_exactly_at_cap_is_allowed(self) -> None:
        ledger = CostLedger("50")
        ledger.reserve("a", "30")
        ledger.reserve("b", "20")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))

    def test_settled_spend_counts_against_cap(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "8")
        ledger.settle("a", "8")
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "2.01")

    def test_rounding_applies_before_cap_check(self) -> None:
        ledger = CostLedger("1.00")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1.005")
        ledger.reserve("a", "1.004")
        self.assertEqual(ledger.snapshot().available, Decimal("0.00"))


class TestInvalidTransitions(unittest.TestCase):
    def test_negative_amounts_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            CostLedger("-1")
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "-0.01")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "-1")

    def test_duplicate_reservation_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_reserving_closed_step_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "1")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.reserve("a", "1")

    def test_settling_unreserved_step_rejected(self) -> None:
        ledger = CostLedger("10")
        with self.assertRaises(LedgerError):
            ledger.settle("ghost", "1")
        with self.assertRaises(LedgerError):
            ledger.release("ghost")

    def test_double_settle_and_settle_after_release_rejected(self) -> None:
        ledger = CostLedger("10")
        ledger.reserve("a", "2")
        ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.settle("a", "1")
        with self.assertRaises(LedgerError):
            ledger.release("a")
        ledger.reserve("b", "2")
        ledger.release("b")
        with self.assertRaises(LedgerError):
            ledger.settle("b", "1")

    def test_failed_operations_leave_no_audit_entry(self) -> None:
        ledger = CostLedger("10")
        for bad in (lambda: ledger.settle("x", "1"), lambda: ledger.reserve("x", "11")):
            with self.assertRaises(LedgerError):
                bad()
        self.assertEqual(ledger.audit_log, ())
        self.assertEqual(ledger.snapshot(), snap("10.00", "0.00", "0.00", "10.00"))


class TestSnapshotsAndAudit(unittest.TestCase):
    def test_snapshot_to_dict_is_ordered_strings(self) -> None:
        ledger = CostLedger("12.5")
        ledger.reserve("a", "2")
        data = ledger.snapshot().to_dict()
        self.assertEqual(list(data), ["cap", "reserved", "settled", "available"])
        self.assertEqual(
            data, {"cap": "12.50", "reserved": "2.00", "settled": "0.00", "available": "10.50"}
        )

    def test_audit_log_is_ordered_and_deterministic(self) -> None:
        def run() -> tuple[AuditEntry, ...]:
            ledger = CostLedger("20")
            ledger.reserve("fetch", "5")
            ledger.reserve("train", "10")
            ledger.settle("fetch", "3.25")
            ledger.release("train")
            return ledger.audit_log

        log = run()
        self.assertEqual(log, run())
        self.assertEqual([e.sequence for e in log], [1, 2, 3, 4])
        self.assertEqual(
            [(e.action, e.step_id, e.amount, e.released) for e in log],
            [
                ("reserve", "fetch", Decimal("5.00"), Decimal("0.00")),
                ("reserve", "train", Decimal("10.00"), Decimal("0.00")),
                ("settle", "fetch", Decimal("3.25"), Decimal("1.75")),
                ("release", "train", Decimal("0.00"), Decimal("10.00")),
            ],
        )
        self.assertEqual(log[-1].snapshot, snap("20.00", "0.00", "3.25", "16.75"))
        self.assertEqual(log[1].snapshot, snap("20.00", "15.00", "0.00", "5.00"))

    def test_audit_log_is_immutable_view(self) -> None:
        ledger = CostLedger("5")
        ledger.reserve("a", "1")
        self.assertIsInstance(ledger.audit_log, tuple)


if __name__ == "__main__":
    unittest.main()
