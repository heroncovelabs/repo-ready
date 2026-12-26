import dataclasses
from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d26o7c_129 import (
    BalanceSnapshot,
    DuplicateReservationError,
    LedgerError,
    NegativeAmountError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)

D = Decimal


def balances(ledger: WorkflowCostLedger) -> tuple[str, str, str, str]:
    return tuple(ledger.snapshot().to_dict().values())


def state(ledger: WorkflowCostLedger):
    return ledger.snapshot(), ledger.released, ledger.audit_log


def test_new_ledger():
    ledger = WorkflowCostLedger(D("10"))
    assert ledger.snapshot() == BalanceSnapshot(D("10"), D("0"), D("0"), D("10"))
    assert list(ledger.snapshot().to_dict().items()) == [
        ("cap", "10.00"),
        ("reserved", "0.00"),
        ("settled", "0.00"),
        ("available", "10.00"),
    ]
    assert ledger.released == D("0")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), ("-0", "0.00")],
)
def test_amounts_round_half_up_to_cents(amount, expected):
    ledger = WorkflowCostLedger(D("10"))
    assert str(ledger.reserve("a", D(amount)).amount) == expected
    assert str(ledger.settle("a", D(amount)).amount) == expected


def test_cap_rounds_down():
    ledger = WorkflowCostLedger(D("10.009"))
    assert balances(ledger)[0] == "10.00"
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", D("10.005"))


def test_sums_are_exact_and_ignore_caller_context():
    with localcontext() as context:
        context.prec = 2
        ledger = WorkflowCostLedger(D("1000.30"))
        ledger.reserve("a", D("1000.10"))
        ledger.reserve("b", D("0.20"))
        assert balances(ledger) == ("1000.30", "1000.30", "0.00", "0.00")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("6"))
    entry = ledger.settle("a", D("2.25"))
    assert entry.released == D("3.75")
    assert ledger.released == D("3.75")
    assert balances(ledger) == ("10.00", "0.00", "2.25", "7.75")


def test_settlement_above_hold_uses_available_budget():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("5"))
    entry = ledger.settle("a", D("5"))
    assert entry.released == D("0")
    assert balances(ledger) == ("10.00", "5.00", "5.00", "0.00")


def test_settlement_past_cap_is_refused_and_hold_stays_open():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("4"))
    ledger.reserve("b", D("5"))
    before = state(ledger)
    with pytest.raises(OverBudgetError):
        ledger.settle("a", D("5.01"))
    assert state(ledger) == before
    assert ledger.settle("a", D("4")).released == D("0")


def test_over_budget_reservation_is_refused():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("7"))
    ledger.settle("a", D("7"))
    before = state(ledger)
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", D("3.01"))
    assert state(ledger) == before
    ledger.reserve("b", D("3"))
    assert balances(ledger) == ("10.00", "3.00", "7.00", "0.00")


@pytest.mark.parametrize("settle_first", [False, True])
def test_duplicate_reservation_is_refused(settle_first):
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("1"))
    if settle_first:
        ledger.settle("a", D("1"))
    before = state(ledger)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert state(ledger) == before


def test_settling_unreserved_or_settled_step_is_refused():
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    before = state(ledger)
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    assert state(ledger) == before


@pytest.mark.parametrize("amount", [D("-1"), D("-0.001")])
def test_negative_amounts_are_refused(amount):
    with pytest.raises(NegativeAmountError):
        WorkflowCostLedger(amount)
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", amount)
    ledger.reserve("a", D("1"))
    before = state(ledger)
    with pytest.raises(NegativeAmountError):
        ledger.settle("a", amount)
    assert state(ledger) == before


@pytest.mark.parametrize("amount", [1, 1.5, "1", None])
def test_non_decimal_amounts_are_refused(amount):
    with pytest.raises(TypeError):
        WorkflowCostLedger(amount)
    with pytest.raises(TypeError):
        WorkflowCostLedger(D("10")).reserve("a", amount)


@pytest.mark.parametrize("amount", [D("NaN"), D("Infinity"), D("1E+200")])
def test_unrepresentable_amounts_are_refused(amount):
    with pytest.raises(LedgerError):
        WorkflowCostLedger(amount)


def test_invalid_step_ids_are_refused():
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(TypeError):
        ledger.reserve(1, D("1"))
    with pytest.raises(LedgerError):
        ledger.reserve("", D("1"))
    assert ledger.audit_log == ()


def test_audit_log_is_ordered_immutable_and_deterministic():
    def run() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger(D("10"))
        ledger.reserve("b", D("3"))
        ledger.reserve("a", D("2"))
        ledger.settle("b", D("1"))
        return ledger

    log = run().audit_log
    assert [(e.sequence, e.action, e.step_id, str(e.amount), str(e.released)) for e in log] == [
        (1, "reserve", "b", "3.00", "0.00"),
        (2, "reserve", "a", "2.00", "0.00"),
        (3, "settle", "b", "1.00", "2.00"),
    ]
    assert log[0].balance == BalanceSnapshot(D("10"), D("3"), D("0"), D("7"))
    assert log[2].balance == BalanceSnapshot(D("10"), D("2"), D("1"), D("7"))
    assert log == run().audit_log
    with pytest.raises(dataclasses.FrozenInstanceError):
        log[0].sequence = 9
