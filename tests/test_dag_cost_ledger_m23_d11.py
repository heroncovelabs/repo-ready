import dataclasses
from decimal import ROUND_FLOOR, Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_d11 import (
    AuditEntry,
    BalanceSnapshot,
    DuplicateReservationError,
    InvalidAmountError,
    InvalidSettlementError,
    OverBudgetError,
    StepRecord,
    WorkflowCostLedger,
)

D = Decimal


def balances(ledger: WorkflowCostLedger) -> tuple[str, str, str, str]:
    return tuple(ledger.snapshot().as_dict().values())


def test_new_ledger():
    ledger = WorkflowCostLedger(D("10"))
    assert list(ledger.snapshot().as_dict().items()) == [
        ("cap", "10.00"),
        ("reserved", "0.00"),
        ("settled", "0.00"),
        ("available", "10.00"),
    ]
    assert ledger.audit_log == ()
    assert ledger.released_usd == D("0.00")


@pytest.mark.parametrize(
    ("raw", "cents"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("0.025", "0.03"), ("1.994999", "1.99")],
)
def test_holds_and_charges_round_half_up(raw, cents):
    ledger = WorkflowCostLedger(D("10"))
    assert f"{ledger.reserve('a', D(raw)).amount:f}" == cents
    assert f"{ledger.settle('a', D(raw)).amount:f}" == cents


def test_cap_rounds_down():
    assert balances(WorkflowCostLedger(D("1.009")))[0] == "1.00"


def test_cent_sums_are_exact():
    ledger = WorkflowCostLedger(D("0.30"))
    for name in ("a", "b", "c"):
        ledger.reserve(name, D("0.10"))
        ledger.settle(name, D("0.10"))
    assert balances(ledger) == ("0.30", "0.00", "0.30", "0.00")


def test_caller_decimal_context_has_no_effect():
    with localcontext() as context:
        context.prec = 3
        context.rounding = ROUND_FLOOR
        ledger = WorkflowCostLedger(D("12345.67"))
        ledger.reserve("a", D("0.005"))
        assert balances(ledger) == ("12345.67", "0.01", "0.00", "12345.66")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("6.00"))
    assert ledger.step("a") == StepRecord("a", D("6.00"), None, D("0.00"))

    entry = ledger.settle("a", D("2.25"))

    assert entry.released == D("3.75")
    assert ledger.released_usd == D("3.75")
    assert ledger.step("a") == StepRecord("a", D("6.00"), D("2.25"), D("3.75"))
    assert balances(ledger) == ("10.00", "0.00", "2.25", "7.75")


def test_zero_charge_releases_whole_hold():
    ledger = WorkflowCostLedger(D("5"))
    ledger.reserve("a", D("5"))
    assert ledger.settle("a", D("-0")).released == D("5.00")
    assert balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("7.00"))
    log = ledger.audit_log
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", D("3.01"))
    assert ledger.audit_log == log
    assert balances(ledger) == ("10.00", "7.00", "0.00", "3.00")
    with pytest.raises(KeyError):
        ledger.step("b")
    ledger.reserve("b", D("3.00"))
    assert balances(ledger) == ("10.00", "10.00", "0.00", "0.00")


def test_overrun_within_available_is_accepted():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("4"))
    assert ledger.settle("a", D("10")).released == D("0.00")
    assert balances(ledger) == ("10.00", "0.00", "10.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_stays_open():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("5"))
    with pytest.raises(OverBudgetError):
        ledger.settle("a", D("5.01"))
    assert balances(ledger) == ("10.00", "9.00", "0.00", "1.00")
    assert len(ledger.audit_log) == 2
    ledger.settle("a", D("5.00"))
    assert balances(ledger) == ("10.00", "5.00", "5.00", "0.00")


def test_duplicate_reservation_is_refused_before_and_after_settlement():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert balances(ledger) == ("10.00", "0.00", "1.00", "9.00")


def test_invalid_settlements_are_refused():
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(InvalidSettlementError):
        ledger.settle("a", D("1"))
    ledger.reserve("a", D("2"))
    ledger.settle("a", D("1"))
    with pytest.raises(InvalidSettlementError):
        ledger.settle("a", D("1"))
    assert balances(ledger) == ("10.00", "0.00", "1.00", "9.00")
    assert len(ledger.audit_log) == 2


@pytest.mark.parametrize("raw", ["-0.001", "-1", "NaN", "Infinity", "1E+200"])
def test_unusable_amounts_are_refused(raw):
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger(D(raw))
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", D(raw))
    ledger.reserve("a", D("1"))
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", D(raw))
    assert balances(ledger) == ("10.00", "1.00", "0.00", "9.00")


@pytest.mark.parametrize("value", [1, 1.5, "1", None])
def test_non_decimal_amounts_raise_type_error(value):
    with pytest.raises(TypeError):
        WorkflowCostLedger(value)
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(TypeError):
        ledger.reserve("a", value)
    ledger.reserve("a", D("1"))
    with pytest.raises(TypeError):
        ledger.settle("a", value)


def test_non_str_step_id_raises_type_error():
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(TypeError):
        ledger.reserve(1, D("1"))
    with pytest.raises(TypeError):
        ledger.settle(1, D("1"))


def test_audit_log_is_ordered_and_deterministic():
    def run() -> tuple[AuditEntry, ...]:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("b", D("4"))
        ledger.reserve("a", D("3"))
        ledger.settle("b", D("1.50"))
        return ledger.audit_log

    zero = D("0.00")
    cap = D("10.00")
    assert run() == (
        AuditEntry(1, "reserve", "b", D("4.00"), zero,
                   BalanceSnapshot(cap, D("4.00"), zero, D("6.00"))),
        AuditEntry(2, "reserve", "a", D("3.00"), zero,
                   BalanceSnapshot(cap, D("7.00"), zero, D("3.00"))),
        AuditEntry(3, "settle", "b", D("1.50"), D("2.50"),
                   BalanceSnapshot(cap, D("3.00"), D("1.50"), D("5.50"))),
    )
    assert run() == run()


def test_records_are_frozen():
    ledger = WorkflowCostLedger(D("10"))
    entry = ledger.reserve("a", D("1"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.amount = D("2")  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.balance.cap = D("2")  # type: ignore[misc]
