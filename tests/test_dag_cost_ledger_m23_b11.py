"""Tests for the exact-Decimal workflow cost ledger."""

from __future__ import annotations

from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_b11 import (
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    ReservationStateError,
    UnknownReservationError,
    WorkflowCostLedger,
)


def _balances(ledger: WorkflowCostLedger) -> tuple[str, ...]:
    return tuple(ledger.snapshot().as_dict().values())


def test_empty_ledger_snapshot() -> None:
    ledger = WorkflowCostLedger("10")
    assert ledger.snapshot().as_dict() == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "0.00",
        "available": "10.00",
    }
    assert ledger.released == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), (3, "3.00")],
)
def test_exact_cent_rounding(amount: str | int, expected: str) -> None:
    entry = WorkflowCostLedger("10").reserve("a", amount)
    assert str(entry.amount) == expected


@pytest.mark.parametrize(
    ("cap", "expected"),
    [("1.005", "1.00"), ("1.009", "1.00"), (Decimal("0.999"), "0.99")],
)
def test_sub_cent_cap_is_rounded_down(cap: str | Decimal, expected: str) -> None:
    assert str(WorkflowCostLedger(cap).snapshot().cap) == expected


def test_sub_cent_cap_cannot_be_over_committed() -> None:
    ledger = WorkflowCostLedger("1.005")
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", "1.01")
    ledger.reserve("a", "1.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "1.01")
    assert _balances(ledger) == ("1.00", "1.00", "0.00", "0.00")


def test_repeated_cents_sum_exactly() -> None:
    ledger = WorkflowCostLedger(Decimal("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
    assert _balances(ledger) == ("0.30", "0.30", "0.00", "0.00")


def test_sums_ignore_ambient_decimal_precision() -> None:
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("1000000000000000000000000000000")
        ledger.reserve("a", "0.01")
        assert str(ledger.snapshot().available) == "999999999999999999999999999999.99"


def test_partial_refund_on_settlement() -> None:
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    entry = ledger.settle("a", "2.25")
    assert entry.released == Decimal("3.75")
    assert ledger.released == Decimal("3.75")
    assert _balances(ledger) == ("10.00", "0.00", "2.25", "7.75")


def test_zero_charge_releases_whole_hold() -> None:
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", "-0").as_dict()["amount"] == "0.00"
    assert ledger.released == Decimal("5.00")
    assert _balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_overrun_within_available_budget() -> None:
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    entry = ledger.settle("a", "7")
    assert entry.released == Decimal("0.00")
    assert _balances(ledger) == ("10.00", "3.00", "7.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_kept() -> None:
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "7.01")
    assert _balances(ledger) == ("10.00", "7.00", "0.00", "3.00")
    assert len(ledger.audit_log) == 2
    ledger.settle("a", "4")
    assert _balances(ledger) == ("10.00", "3.00", "4.00", "3.00")


def test_over_budget_reservation_refused() -> None:
    ledger = WorkflowCostLedger("1.00")
    ledger.reserve("a", "0.60")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "0.41")
    assert _balances(ledger) == ("1.00", "0.60", "0.00", "0.40")
    assert len(ledger.audit_log) == 1
    ledger.reserve("b", "0.40")
    assert _balances(ledger) == ("1.00", "1.00", "0.00", "0.00")


def test_duplicate_reservation_refused_before_and_after_settlement() -> None:
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert len(ledger.audit_log) == 2


def test_invalid_settlements() -> None:
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnknownReservationError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(ReservationStateError):
        ledger.settle("a", "1")
    assert _balances(ledger) == ("10.00", "0.00", "1.00", "9.00")


@pytest.mark.parametrize("bad", ["-1", "-0.001", -1, "NaN", "Infinity", "abc"])
def test_invalid_amount_values(bad: str | int) -> None:
    with pytest.raises(ValueError):
        WorkflowCostLedger(bad)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert len(ledger.audit_log) == 1


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad: object) -> None:
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WorkflowCostLedger("10").reserve("a", bad)  # type: ignore[arg-type]


def test_invalid_step_ids() -> None:
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("", "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")  # type: ignore[arg-type]


def test_errors_share_a_base_class() -> None:
    for error in (
        OverBudgetError,
        DuplicateReservationError,
        UnknownReservationError,
        ReservationStateError,
    ):
        assert issubclass(error, LedgerError)


def test_audit_log_is_ordered_and_deterministic() -> None:
    def run() -> list[dict[str, object]]:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "4")
        ledger.reserve("a", "2")
        ledger.settle("b", "1.50")
        return [entry.as_dict() for entry in ledger.audit_log]

    log = run()
    assert log == run()
    assert [(e["sequence"], e["action"], e["step_id"]) for e in log] == [
        (1, "reserve", "b"),
        (2, "reserve", "a"),
        (3, "settle", "b"),
    ]
    assert log[2] == {
        "sequence": 3,
        "action": "settle",
        "step_id": "b",
        "amount": "1.50",
        "released": "2.50",
        "balance": {"cap": "10.00", "reserved": "2.00", "settled": "1.50", "available": "6.50"},
    }
