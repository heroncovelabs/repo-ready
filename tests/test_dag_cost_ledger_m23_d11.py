import dataclasses
from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_d11 import (
    AuditEntry,
    BalanceSnapshot,
    DagCostLedger,
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
)


def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(Decimal(cap), Decimal(reserved), Decimal(settled), Decimal(available))


def test_new_ledger():
    ledger = DagCostLedger("10")
    assert ledger.snapshot() == balance("10.00", "0.00", "0.00", "10.00")
    assert str(ledger.snapshot().cap) == "10.00"
    assert ledger.audit_log == ()
    assert ledger.holds == {}
    assert ledger.settled_charges == {}
    assert ledger.released == Decimal("0.00")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("1.025", "1.03"), (2, "2.00")],
)
def test_holds_and_charges_round_half_up_to_cents(raw, expected):
    ledger = DagCostLedger("10")
    assert str(ledger.reserve("a", raw).amount) == expected
    assert str(ledger.settle("a", raw).amount) == expected


def test_cap_rounds_down():
    assert str(DagCostLedger("10.009").snapshot().cap) == "10.00"


def test_repeated_cents_are_exact():
    ledger = DagCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, Decimal("0.10"))
        ledger.settle(step, Decimal("0.10"))
    assert ledger.snapshot() == balance("0.30", "0.00", "0.30", "0.00")


def test_caller_decimal_context_does_not_affect_results():
    with localcontext() as context:
        context.prec = 2
        ledger = DagCostLedger("1000.00")
        ledger.reserve("a", "123.45")
        ledger.settle("a", "100.01")
    assert ledger.snapshot() == balance("1000.00", "0.00", "100.01", "899.99")
    assert ledger.released == Decimal("23.44")


def test_partial_refund_and_ordered_audit_log():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    ledger.settle("a", "1.25")
    zero = Decimal("0.00")
    assert ledger.audit_log == (
        AuditEntry(1, "reserve", "a", Decimal("4.00"), zero, balance("10", "4", "0", "6")),
        AuditEntry(2, "reserve", "b", Decimal("5.00"), zero, balance("10", "9", "0", "1")),
        AuditEntry(
            3,
            "settle",
            "a",
            Decimal("1.25"),
            Decimal("2.75"),
            balance("10", "5", "1.25", "3.75"),
        ),
    )
    assert ledger.released == Decimal("2.75")
    assert ledger.holds == {"b": Decimal("5.00")}
    assert ledger.settled_charges == {"a": Decimal("1.25")}


def test_zero_charge_releases_whole_hold():
    ledger = DagCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", 0).released == Decimal("5.00")
    assert ledger.snapshot() == balance("5", "0", "0", "5")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = DagCostLedger("1.00")
    ledger.reserve("a", "0.60")
    before = (ledger.snapshot(), ledger.audit_log, ledger.holds)
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "0.41")
    assert (ledger.snapshot(), ledger.audit_log, ledger.holds) == before
    ledger.reserve("b", "0.40")
    assert ledger.snapshot().available == Decimal("0.00")


def test_settled_charges_still_count_against_cap():
    ledger = DagCostLedger("1.00")
    ledger.reserve("a", "1.00")
    ledger.settle("a", "0.70")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "0.31")


def test_overrun_is_allowed_only_within_available_balance():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "5.01")
    assert ledger.holds == {"a": Decimal("4.00"), "b": Decimal("5.00")}
    assert len(ledger.audit_log) == 2
    entry = ledger.settle("a", "5.00")
    assert entry.released == Decimal("0.00")
    assert entry.balance == balance("10", "5", "5", "0")


@pytest.mark.parametrize("settle_first", [False, True])
def test_duplicate_reservation_is_refused(settle_first):
    ledger = DagCostLedger("10")
    ledger.reserve("a", "1")
    if settle_first:
        ledger.settle("a", "1")
    before = (ledger.snapshot(), ledger.audit_log)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert (ledger.snapshot(), ledger.audit_log) == before


def test_settling_unreserved_or_already_settled_step_is_refused():
    ledger = DagCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert len(ledger.audit_log) == 2


@pytest.mark.parametrize("bad", ["-1", "-0.001", -1, "NaN", "Infinity", "abc", "1E+30"])
def test_invalid_amount_values(bad):
    with pytest.raises(ValueError):
        DagCostLedger(bad)
    ledger = DagCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert len(ledger.audit_log) == 1


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad):
    with pytest.raises(TypeError):
        DagCostLedger(bad)
    with pytest.raises(TypeError):
        DagCostLedger("10").reserve("a", bad)


def test_negative_zero_is_plain_zero():
    assert str(DagCostLedger("-0").snapshot().cap) == "0.00"


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError)])
def test_invalid_step_id(step_id, error):
    ledger = DagCostLedger("10")
    with pytest.raises(error):
        ledger.reserve(step_id, "1")
    with pytest.raises(error):
        ledger.settle(step_id, "1")


def test_error_hierarchy():
    for error in (OverBudgetError, DuplicateReservationError, UnreservedStepError):
        assert issubclass(error, LedgerError)
    assert issubclass(LedgerError, ValueError)


def test_outputs_are_immutable_and_deterministic():
    def run() -> DagCostLedger:
        ledger = DagCostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "2")
        return ledger

    first, second = run(), run()
    assert first.audit_log == second.audit_log
    assert first.snapshot() == second.snapshot()
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.snapshot().cap = Decimal("99")  # type: ignore[misc]
    first.holds["x"] = Decimal("1")
    assert first.holds == {}
