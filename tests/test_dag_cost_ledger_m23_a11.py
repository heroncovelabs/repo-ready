"""Tests for the workflow cost ledger."""

from __future__ import annotations

from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_m23_a11 import (
    BudgetExceededError,
    CostLedger,
    DuplicateReservationError,
    LedgerError,
    NegativeAmountError,
    StepRecord,
    UnreservedStepError,
)


def _balances(ledger: CostLedger) -> tuple[str, str, str, str]:
    data = ledger.snapshot().to_dict()
    return data["cap"], data["reserved"], data["settled"], data["available"]


def test_new_ledger_snapshot() -> None:
    ledger = CostLedger("10")

    assert list(ledger.snapshot().to_dict()) == ["cap", "reserved", "settled", "available"]
    assert _balances(ledger) == ("10.00", "0.00", "0.00", "10.00")
    assert ledger.audit_log() == ()
    assert ledger.steps() == ()


def test_exact_cent_rounding() -> None:
    ledger = CostLedger("1.00")

    assert ledger.reserve("a", "0.005").amount == Decimal("0.01")
    assert ledger.reserve("b", Decimal("0.0049")).amount == Decimal("0.00")
    assert ledger.reserve("c", "0.125").amount == Decimal("0.13")
    assert ledger.settle("c", "0.115").amount == Decimal("0.12")
    assert _balances(ledger) == ("1.00", "0.01", "0.12", "0.87")


def test_repeated_cents_do_not_drift() -> None:
    ledger = CostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
        ledger.settle(step, "0.10")

    assert _balances(ledger) == ("0.30", "0.00", "0.30", "0.00")


def test_cap_is_rounded_down() -> None:
    ledger = CostLedger("10.009")

    assert _balances(ledger)[0] == "10.00"
    with pytest.raises(BudgetExceededError):
        ledger.reserve("a", "10.01")


def test_large_amounts_stay_exact() -> None:
    cap = "1" + "0" * 40 + ".01"
    ledger = CostLedger(cap)
    ledger.reserve("a", "0.01")

    assert ledger.snapshot().available == Decimal("1" + "0" * 40 + ".00")


def test_partial_refund_on_settlement() -> None:
    ledger = CostLedger("10.00")
    ledger.reserve("a", "6.00")
    entry = ledger.settle("a", "2.50")

    assert entry.released == Decimal("3.50")
    assert ledger.released == Decimal("3.50")
    assert _balances(ledger) == ("10.00", "0.00", "2.50", "7.50")
    assert ledger.steps() == (
        StepRecord("a", Decimal("6.00"), Decimal("2.50"), Decimal("3.50")),
    )
    ledger.reserve("b", "7.50")
    assert _balances(ledger) == ("10.00", "7.50", "2.50", "0.00")


def test_zero_settlement_releases_whole_hold() -> None:
    ledger = CostLedger("5")
    ledger.reserve("a", "5")

    assert ledger.settle("a", "-0").to_dict()["amount"] == "0.00"
    assert ledger.released == Decimal("5.00")
    assert _balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_over_budget_reservation_is_refused_without_side_effects() -> None:
    ledger = CostLedger("10.00")
    ledger.reserve("a", "7.00")
    log = ledger.audit_log()

    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "3.01")

    assert ledger.audit_log() == log
    assert _balances(ledger) == ("10.00", "7.00", "0.00", "3.00")
    ledger.reserve("b", "3.00")
    assert _balances(ledger)[3] == "0.00"


def test_overage_is_limited_by_available_balance() -> None:
    ledger = CostLedger("10.00")
    ledger.reserve("a", "4.00")
    ledger.reserve("b", "5.00")

    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "5.01")
    assert _balances(ledger) == ("10.00", "9.00", "0.00", "1.00")

    assert ledger.settle("a", "5.00").released == Decimal("0.00")
    assert _balances(ledger) == ("10.00", "5.00", "5.00", "0.00")


def test_invalid_transitions() -> None:
    ledger = CostLedger("10")

    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")

    assert len(ledger.audit_log()) == 2


@pytest.mark.parametrize("amount", ["-1", "-0.001", -1, Decimal("-0.01")])
def test_negative_amounts_are_rejected(amount: object) -> None:
    with pytest.raises(NegativeAmountError):
        CostLedger(amount)
    ledger = CostLedger("10")
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", amount)
    ledger.reserve("a", "1")
    with pytest.raises(NegativeAmountError):
        ledger.settle("a", amount)
    assert _balances(ledger) == ("10.00", "1.00", "0.00", "9.00")


@pytest.mark.parametrize("amount", [1.5, True, None])
def test_non_decimal_types_are_rejected(amount: object) -> None:
    with pytest.raises(TypeError):
        CostLedger(amount)
    with pytest.raises(TypeError):
        CostLedger("10").reserve("a", amount)


@pytest.mark.parametrize("amount", ["abc", "NaN", "Infinity", "1E+5000"])
def test_unusable_values_are_rejected(amount: str) -> None:
    with pytest.raises(ValueError):
        CostLedger(amount)


def test_step_id_is_validated() -> None:
    ledger = CostLedger("10")

    with pytest.raises(ValueError):
        ledger.reserve("", "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_errors_share_a_base_class() -> None:
    for error in (
        BudgetExceededError,
        DuplicateReservationError,
        NegativeAmountError,
        UnreservedStepError,
    ):
        assert issubclass(error, LedgerError)


def test_audit_log_is_ordered_and_deterministic() -> None:
    def run() -> list[dict[str, object]]:
        ledger = CostLedger("10")
        ledger.reserve("b", "4")
        ledger.reserve("a", "3")
        ledger.settle("b", "1.25")
        return [entry.to_dict() for entry in ledger.audit_log()]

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
        "amount": "1.25",
        "released": "2.75",
        "balance": {
            "cap": "10.00",
            "reserved": "3.00",
            "settled": "1.25",
            "available": "5.75",
        },
    }
