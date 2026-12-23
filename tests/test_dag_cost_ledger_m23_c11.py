import dataclasses
import json
from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_c11 import (
    BalanceSnapshot,
    BudgetExceededError,
    CostLedger,
    DuplicateReservationError,
    LedgerError,
    NegativeAmountError,
    UnreservedStepError,
)

D = Decimal


def balances(ledger: CostLedger) -> tuple[str, str, str, str]:
    return tuple(ledger.snapshot().as_dict().values())


def test_new_ledger():
    ledger = CostLedger(D("10"))
    assert ledger.snapshot() == BalanceSnapshot(D("10.00"), D("0.00"), D("0.00"), D("10.00"))
    assert list(ledger.snapshot().as_dict()) == ["cap", "reserved", "settled", "available"]
    assert balances(ledger) == ("10.00", "0.00", "0.00", "10.00")
    assert str(ledger.released) == "0.00"
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), ("3", "3.00")],
)
def test_amounts_round_half_up_to_cents(raw, expected):
    ledger = CostLedger(D("10"))
    assert str(ledger.reserve("a", D(raw)).amount) == expected
    assert str(ledger.settle("a", D(raw)).amount) == expected


def test_cap_rounds_down():
    assert str(CostLedger(D("10.009")).snapshot().cap) == "10.00"


def test_repeated_cents_are_exact():
    ledger = CostLedger(D("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, D("0.10"))
        ledger.settle(step, D("0.10"))
    assert balances(ledger) == ("0.30", "0.00", "0.30", "0.00")


def test_caller_decimal_context_does_not_affect_results():
    with localcontext() as context:
        context.prec = 3
        ledger = CostLedger(D("12345.67"))
        ledger.reserve("a", D("0.01"))
        assert balances(ledger) == ("12345.67", "0.01", "0.00", "12345.66")


def test_partial_refund_on_settlement():
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("6"))
    ledger.reserve("b", D("3"))
    entry = ledger.settle("a", D("2.25"))
    assert entry.released == D("3.75")
    assert ledger.released == D("3.75")
    assert balances(ledger) == ("10.00", "3.00", "2.25", "4.75")
    ledger.settle("b", D("0"))
    assert ledger.released == D("6.75")
    assert balances(ledger) == ("10.00", "0.00", "2.25", "7.75")


def test_reserving_exactly_the_cap_then_one_more_cent():
    ledger = CostLedger(D("5"))
    ledger.reserve("a", D("5"))
    before = (ledger.snapshot(), ledger.audit_log)
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", D("0.01"))
    assert (ledger.snapshot(), ledger.audit_log) == before
    with pytest.raises(UnreservedStepError):
        ledger.settle("b", D("0"))


def test_settled_charges_count_against_cap():
    ledger = CostLedger(D("5"))
    ledger.reserve("a", D("4"))
    ledger.settle("a", D("4"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", D("1.01"))
    ledger.reserve("b", D("1"))


def test_overrun_within_available_is_charged():
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("2"))
    ledger.reserve("b", D("5"))
    entry = ledger.settle("a", D("5"))
    assert str(entry.released) == "0.00"
    assert balances(ledger) == ("10.00", "5.00", "5.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_survives():
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("2"))
    ledger.reserve("b", D("5"))
    before = (ledger.snapshot(), ledger.audit_log, ledger.released)
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("5.01"))
    assert (ledger.snapshot(), ledger.audit_log, ledger.released) == before
    ledger.settle("a", D("2"))


@pytest.mark.parametrize("settle_first", [False, True])
def test_duplicate_reservation_is_refused(settle_first):
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("1"))
    if settle_first:
        ledger.settle("a", D("1"))
    before = (ledger.snapshot(), ledger.audit_log)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert (ledger.snapshot(), ledger.audit_log) == before


def test_unreserved_and_double_settlement_are_refused():
    ledger = CostLedger(D("10"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("missing", D("1"))
    ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    assert len(ledger.audit_log) == 2


@pytest.mark.parametrize("raw", ["-1", "-0.001"])
def test_negative_amounts_are_refused(raw):
    with pytest.raises(NegativeAmountError):
        CostLedger(D(raw))
    ledger = CostLedger(D("10"))
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", D(raw))
    ledger.reserve("a", D("1"))
    with pytest.raises(NegativeAmountError):
        ledger.settle("a", D(raw))
    assert balances(ledger) == ("10.00", "1.00", "0.00", "9.00")


def test_negative_zero_is_normalised():
    assert str(CostLedger(D("-0")).snapshot().cap) == "0.00"


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (1.0, TypeError),
        (1, TypeError),
        ("1", TypeError),
        (None, TypeError),
        (D("NaN"), ValueError),
        (D("Infinity"), ValueError),
        (D("1E+200"), ValueError),
    ],
)
def test_invalid_amounts(value, error):
    with pytest.raises(error):
        CostLedger(value)
    ledger = CostLedger(D("10"))
    with pytest.raises(error):
        ledger.reserve("a", value)
    ledger.reserve("a", D("1"))
    with pytest.raises(error):
        ledger.settle("a", value)


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError)])
def test_invalid_step_id(step_id, error):
    ledger = CostLedger(D("10"))
    with pytest.raises(error):
        ledger.reserve(step_id, D("1"))
    with pytest.raises(error):
        ledger.settle(step_id, D("1"))


def test_refusals_share_a_base_class():
    for error in (
        NegativeAmountError,
        BudgetExceededError,
        DuplicateReservationError,
        UnreservedStepError,
    ):
        assert issubclass(error, LedgerError)
    assert issubclass(LedgerError, ValueError)


def test_audit_log_is_ordered_and_deterministic():
    def run() -> list[dict[str, object]]:
        ledger = CostLedger(D("10"))
        ledger.reserve("a", D("4"))
        ledger.settle("a", D("1.5"))
        return [entry.as_dict() for entry in ledger.audit_log]

    expected = [
        {
            "sequence": 1,
            "action": "reserve",
            "step_id": "a",
            "amount": "4.00",
            "released": "0.00",
            "balance": {"cap": "10.00", "reserved": "4.00", "settled": "0.00", "available": "6.00"},
        },
        {
            "sequence": 2,
            "action": "settle",
            "step_id": "a",
            "amount": "1.50",
            "released": "2.50",
            "balance": {"cap": "10.00", "reserved": "0.00", "settled": "1.50", "available": "8.50"},
        },
    ]
    assert json.dumps(run()) == json.dumps(expected)
    assert json.dumps(run()) == json.dumps(run())


def test_snapshots_and_entries_are_immutable():
    ledger = CostLedger(D("10"))
    entry = ledger.reserve("a", D("1"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.sequence = 9  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ledger.snapshot().cap = D("99")  # type: ignore[misc]
