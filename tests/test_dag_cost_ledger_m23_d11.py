import dataclasses
from decimal import ROUND_DOWN, Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_d11 import (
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
    return tuple(ledger.snapshot().to_dict().values())


def test_empty_ledger():
    ledger = CostLedger(D("10"))
    assert ledger.snapshot() == BalanceSnapshot(D("10.00"), D("0.00"), D("0.00"), D("10.00"))
    assert list(ledger.snapshot().to_dict()) == ["cap", "reserved", "settled", "available"]
    assert balances(ledger) == ("10.00", "0.00", "0.00", "10.00")
    assert ledger.audit_log == ()
    assert str(ledger.released) == "0.00"


@pytest.mark.parametrize(
    ("raw", "rounded"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.005", "1.01"), ("1.0149", "1.01"), ("2", "2.00")],
)
def test_exact_cent_rounding(raw, rounded):
    ledger = CostLedger(D("10"))
    assert str(ledger.reserve("a", D(raw)).amount) == rounded
    assert str(ledger.settle("a", D(raw)).amount) == rounded
    assert str(ledger.snapshot().settled) == rounded


@pytest.mark.parametrize(
    ("raw", "cap"), [("0.995", "0.99"), ("0.999", "0.99"), ("0.009", "0.00"), ("1", "1.00")]
)
def test_sub_cent_cap_is_rounded_down(raw, cap):
    assert str(CostLedger(D(raw)).snapshot().cap) == cap


def test_sub_cent_cap_cannot_be_exceeded():
    ledger = CostLedger(D("0.995"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("a", D("1.00"))
    ledger.reserve("a", D("0.99"))
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("1.00"))
    ledger.settle("a", D("0.99"))
    assert balances(ledger) == ("0.99", "0.00", "0.99", "0.00")


def test_repeated_cents_do_not_drift():
    ledger = CostLedger(D("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, D("0.10"))
        ledger.settle(step, D("0.10"))
    assert balances(ledger) == ("0.30", "0.00", "0.30", "0.00")


def test_caller_decimal_context_does_not_change_results():
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_DOWN
        ledger = CostLedger(D("12345.68"))
        ledger.reserve("a", D("0.005"))
        assert balances(ledger) == ("12345.68", "0.01", "0.00", "12345.67")


def test_partial_refund_on_settlement():
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("6"))
    entry = ledger.settle("a", D("2.25"))
    assert entry.released == D("3.75")
    assert ledger.released == D("3.75")
    assert balances(ledger) == ("10.00", "0.00", "2.25", "7.75")


def test_zero_settlement_releases_whole_hold():
    ledger = CostLedger(D("5"))
    ledger.reserve("a", D("5"))
    assert ledger.settle("a", D("-0")).released == D("5.00")
    assert balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = CostLedger(D("1.00"))
    ledger.reserve("a", D("0.60"))
    ledger.settle("a", D("0.50"))
    ledger.reserve("b", D("0.30"))
    log = ledger.audit_log
    with pytest.raises(BudgetExceededError):
        ledger.reserve("c", D("0.21"))
    assert ledger.audit_log == log
    assert balances(ledger) == ("1.00", "0.30", "0.50", "0.20")
    ledger.reserve("c", D("0.20"))
    assert ledger.snapshot().available == D("0.00")


def test_overrun_within_available_is_accepted():
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("3"))
    entry = ledger.settle("a", D("7"))
    assert entry.released == D("0.00")
    assert balances(ledger) == ("10.00", "3.00", "7.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_stays_open():
    ledger = CostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("3"))
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("7.01"))
    assert balances(ledger) == ("10.00", "7.00", "0.00", "3.00")
    assert len(ledger.audit_log) == 2
    ledger.settle("a", D("4"))
    assert balances(ledger) == ("10.00", "3.00", "4.00", "3.00")


def test_invalid_transitions():
    ledger = CostLedger(D("10"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    ledger.reserve("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert len(ledger.audit_log) == 2
    assert balances(ledger) == ("10.00", "0.00", "1.00", "9.00")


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
    assert issubclass(NegativeAmountError, LedgerError)


@pytest.mark.parametrize("value", [1, 1.5, "1", None])
def test_non_decimal_amounts_raise_type_error(value):
    with pytest.raises(TypeError):
        CostLedger(value)
    ledger = CostLedger(D("10"))
    with pytest.raises(TypeError):
        ledger.reserve("a", value)
    ledger.reserve("a", D("1"))
    with pytest.raises(TypeError):
        ledger.settle("a", value)


@pytest.mark.parametrize("raw", ["NaN", "sNaN", "Infinity", "-Infinity", "1E+200"])
def test_unusable_decimals_raise_value_error(raw):
    with pytest.raises(ValueError):
        CostLedger(D(raw))


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError)])
def test_invalid_step_ids(step_id, error):
    ledger = CostLedger(D("10"))
    with pytest.raises(error):
        ledger.reserve(step_id, D("1"))
    with pytest.raises(error):
        ledger.settle(step_id, D("1"))


def test_audit_log_is_ordered_deterministic_and_immutable():
    def run() -> CostLedger:
        ledger = CostLedger(D("10"))
        ledger.reserve("b", D("2"))
        ledger.reserve("a", D("3"))
        ledger.settle("a", D("1"))
        return ledger

    log = run().audit_log
    assert log == run().audit_log
    assert [(e.sequence, e.action, e.step_id, str(e.amount), str(e.released)) for e in log] == [
        (1, "reserve", "b", "2.00", "0.00"),
        (2, "reserve", "a", "3.00", "0.00"),
        (3, "settle", "a", "1.00", "2.00"),
    ]
    assert [tuple(e.balance.to_dict().values()) for e in log] == [
        ("10.00", "2.00", "0.00", "8.00"),
        ("10.00", "5.00", "0.00", "5.00"),
        ("10.00", "2.00", "1.00", "7.00"),
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        log[0].amount = D("0")  # type: ignore[misc]
