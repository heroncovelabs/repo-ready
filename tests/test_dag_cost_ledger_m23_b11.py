from __future__ import annotations

from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_b11 import (
    BalanceSnapshot,
    BudgetExceededError,
    DuplicateReservationError,
    InvalidAmountError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


def balances(ledger: WorkflowCostLedger) -> tuple[str, ...]:
    return tuple(ledger.snapshot().as_dict().values())


def test_new_ledger_snapshot() -> None:
    ledger = WorkflowCostLedger(D("10"))
    assert ledger.snapshot() == BalanceSnapshot(D("10.00"), D("0.00"), D("0.00"), D("10.00"))
    assert list(ledger.snapshot().as_dict()) == ["cap", "reserved", "settled", "available"]
    assert balances(ledger) == ("10.00", "0.00", "0.00", "10.00")
    assert ledger.released == D("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), ("3", "3.00")],
)
def test_step_amounts_round_half_up_to_cents(raw: str, expected: str) -> None:
    ledger = WorkflowCostLedger(D("10"))
    assert str(ledger.reserve("a", D(raw)).amount) == expected
    assert str(ledger.settle("a", D(raw)).amount) == expected


def test_cap_rounds_down() -> None:
    ledger = WorkflowCostLedger(D("10.009"))
    assert balances(ledger)[0] == "10.00"
    with pytest.raises(BudgetExceededError):
        ledger.reserve("a", D("10.01"))


def test_repeated_cents_are_exact() -> None:
    ledger = WorkflowCostLedger(D("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, D("0.10"))
        ledger.settle(step, D("0.10"))
    assert balances(ledger) == ("0.30", "0.00", "0.30", "0.00")


def test_arithmetic_ignores_caller_context() -> None:
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger(D("12345.67"))
        ledger.reserve("a", D("0.01"))
        assert balances(ledger) == ("12345.67", "0.01", "0.00", "12345.66")


def test_partial_refund_on_settlement() -> None:
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("6.00"))
    entry = ledger.settle("a", D("2.25"))
    assert entry.released == D("3.75")
    assert ledger.released == D("3.75")
    assert balances(ledger) == ("10.00", "0.00", "2.25", "7.75")


def test_zero_charge_releases_whole_hold() -> None:
    ledger = WorkflowCostLedger(D("5"))
    ledger.reserve("a", D("5"))
    assert ledger.settle("a", D("-0")).released == D("5.00")
    assert balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_overrun_within_available_is_charged() -> None:
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("3"))
    entry = ledger.settle("a", D("7"))
    assert entry.released == D("0.00")
    assert balances(ledger) == ("10.00", "3.00", "7.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_stays_open() -> None:
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("3"))
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("7.01"))
    assert balances(ledger) == ("10.00", "7.00", "0.00", "3.00")
    assert len(ledger.audit_log) == 2
    ledger.settle("a", D("4"))


def test_over_budget_reservation_is_refused_without_side_effects() -> None:
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("6"))
    ledger.settle("a", D("6"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", D("4.01"))
    assert balances(ledger) == ("10.00", "0.00", "6.00", "4.00")
    assert len(ledger.audit_log) == 2
    ledger.reserve("b", D("4.00"))
    assert balances(ledger) == ("10.00", "4.00", "6.00", "0.00")


def test_duplicate_reservation_is_refused_even_after_settlement() -> None:
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert len(ledger.audit_log) == 2


def test_settling_unreserved_or_settled_step_is_refused() -> None:
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    assert balances(ledger) == ("10.00", "0.00", "1.00", "9.00")


@pytest.mark.parametrize("raw", ["-0.001", "-1", "NaN", "Infinity"])
def test_invalid_amounts_are_refused(raw: str) -> None:
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger(D(raw))
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", D(raw))
    ledger.reserve("a", D("1"))
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", D(raw))
    assert len(ledger.audit_log) == 1


@pytest.mark.parametrize("value", [1.5, 1, "1.00", None])
def test_non_decimal_amounts_are_refused(value: object) -> None:
    with pytest.raises(TypeError):
        WorkflowCostLedger(value)  # type: ignore[arg-type]
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(TypeError):
        ledger.reserve("a", value)  # type: ignore[arg-type]
    ledger.reserve("a", D("1"))
    with pytest.raises(TypeError):
        ledger.settle("a", value)  # type: ignore[arg-type]


def test_invalid_step_ids_are_refused() -> None:
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(TypeError):
        ledger.reserve(1, D("1"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.settle("", D("1"))


def test_audit_log_is_ordered_and_deterministic() -> None:
    def run() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("b", D("3"))
        ledger.reserve("a", D("2"))
        ledger.settle("b", D("1"))
        return ledger

    log = run().audit_log
    assert log == run().audit_log
    assert [(e.sequence, e.action, e.step_id) for e in log] == [
        (1, "reserve", "b"),
        (2, "reserve", "a"),
        (3, "settle", "b"),
    ]
    assert log[0].balance.available == D("7.00")
    assert log[2].balance == BalanceSnapshot(D("10.00"), D("2.00"), D("1.00"), D("7.00"))
