import dataclasses
from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d24a6_271 import (
    AuditEntry,
    BalanceSnapshot,
    BudgetExceededError,
    DuplicateReservationError,
    LedgerError,
    NegativeAmountError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


def balances(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(D(cap), D(reserved), D(settled), D(available))


def state(ledger: WorkflowCostLedger):
    return ledger.snapshot(), ledger.released, ledger.audit_log


def test_new_ledger():
    ledger = WorkflowCostLedger(D("10"))
    assert ledger.snapshot() == balances("10.00", "0.00", "0.00", "10.00")
    assert str(ledger.snapshot().cap) == "10.00"
    assert ledger.released == D("0.00")
    assert ledger.audit_log == ()


def test_partial_refund_and_ordered_audit_log():
    ledger = WorkflowCostLedger(D("10.00"))
    first = ledger.reserve("extract", D("4.00"))
    second = ledger.reserve("load", D("3.00"))
    third = ledger.settle("extract", D("1.25"))

    assert ledger.snapshot() == balances("10.00", "3.00", "1.25", "5.75")
    assert ledger.released == D("2.75")
    assert ledger.audit_log == (first, second, third)
    assert ledger.audit_log == (
        AuditEntry(
            1, "reserve", "extract", D("4.00"), D("0"), balances("10", "4", "0", "6")
        ),
        AuditEntry(2, "reserve", "load", D("3.00"), D("0"), balances("10", "7", "0", "3")),
        AuditEntry(
            3, "settle", "extract", D("1.25"), D("2.75"), balances("10", "3", "1.25", "5.75")
        ),
    )


@pytest.mark.parametrize(("actual", "released"), [("0", "5.00"), ("5.00", "0.00")])
def test_full_refund_and_exact_settlement(actual, released):
    ledger = WorkflowCostLedger(D("5.00"))
    ledger.reserve("a", D("5.00"))
    assert ledger.settle("a", D(actual)).released == D(released)
    assert ledger.snapshot().reserved == D("0")
    assert ledger.snapshot().available == D(released)


@pytest.mark.parametrize(
    ("raw", "cents"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), ("3", "3.00")],
)
def test_amounts_round_half_up_to_cents(raw, cents):
    ledger = WorkflowCostLedger(D("10"))
    assert str(ledger.reserve("a", D(raw)).amount) == cents
    assert str(ledger.settle("a", D(raw)).amount) == cents
    assert str(ledger.snapshot().settled) == cents


def test_cap_rounds_down():
    ledger = WorkflowCostLedger(D("0.019"))
    assert ledger.snapshot().cap == D("0.01")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("a", D("0.02"))


def test_repeated_cents_accumulate_exactly():
    ledger = WorkflowCostLedger(D("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, D("0.10"))
        ledger.settle(step, D("0.10"))
    assert ledger.snapshot() == balances("0.30", "0.00", "0.30", "0.00")


def test_caller_decimal_context_does_not_affect_results():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger(D("123456.78"))
        ledger.reserve("a", D("0.01"))
        assert ledger.snapshot().available == D("123456.77")


def test_over_budget_reservation_is_refused_without_changes():
    ledger = WorkflowCostLedger(D("5.00"))
    ledger.reserve("a", D("3.00"))
    ledger.settle("a", D("2.00"))
    ledger.reserve("b", D("2.00"))
    before = state(ledger)
    with pytest.raises(BudgetExceededError):
        ledger.reserve("c", D("1.01"))
    assert state(ledger) == before
    ledger.reserve("c", D("1.00"))
    assert ledger.snapshot().available == D("0")


def test_charge_above_hold_uses_available_balance():
    ledger = WorkflowCostLedger(D("5.00"))
    ledger.reserve("a", D("2.00"))
    ledger.reserve("b", D("2.00"))
    before = state(ledger)
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("3.01"))
    assert state(ledger) == before

    assert ledger.settle("a", D("3.00")).released == D("0")
    assert ledger.snapshot() == balances("5.00", "2.00", "3.00", "0.00")


def test_duplicate_reservation_is_refused_before_and_after_settlement():
    ledger = WorkflowCostLedger(D("5"))
    ledger.reserve("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    before = state(ledger)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert state(ledger) == before


def test_unreserved_and_double_settlement_are_refused():
    ledger = WorkflowCostLedger(D("5"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("0"))
    ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    before = state(ledger)
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    assert state(ledger) == before


@pytest.mark.parametrize("raw", ["-0.001", "-1"])
def test_negative_amounts_are_refused(raw):
    with pytest.raises(NegativeAmountError):
        WorkflowCostLedger(D(raw))
    ledger = WorkflowCostLedger(D("5"))
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", D(raw))
    ledger.reserve("a", D("1"))
    before = state(ledger)
    with pytest.raises(NegativeAmountError):
        ledger.settle("a", D(raw))
    assert state(ledger) == before


def test_negative_zero_is_normalised():
    ledger = WorkflowCostLedger(D("-0"))
    assert str(ledger.snapshot().cap) == "0.00"
    assert str(ledger.reserve("a", D("-0")).amount) == "0.00"


@pytest.mark.parametrize("value", [1, 1.0, "1", None])
def test_non_decimal_amounts_raise_type_error(value):
    with pytest.raises(TypeError):
        WorkflowCostLedger(value)
    ledger = WorkflowCostLedger(D("5"))
    with pytest.raises(TypeError):
        ledger.reserve("a", value)
    ledger.reserve("a", D("1"))
    with pytest.raises(TypeError):
        ledger.settle("a", value)


@pytest.mark.parametrize("raw", ["NaN", "sNaN", "Infinity", "-Infinity", "1E+5000"])
def test_unrepresentable_amounts_raise_value_error(raw):
    with pytest.raises(ValueError):
        WorkflowCostLedger(D(raw))
    with pytest.raises(ValueError):
        WorkflowCostLedger(D("5")).reserve("a", D(raw))


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError)])
def test_invalid_step_ids(step_id, error):
    ledger = WorkflowCostLedger(D("5"))
    with pytest.raises(error):
        ledger.reserve(step_id, D("1"))
    with pytest.raises(error):
        ledger.settle(step_id, D("1"))


def test_errors_share_a_base_class():
    for error in (
        NegativeAmountError,
        BudgetExceededError,
        DuplicateReservationError,
        UnreservedStepError,
    ):
        assert issubclass(error, LedgerError)


def test_output_is_deterministic_and_immutable():
    def run() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger(D("5"))
        ledger.reserve("a", D("2"))
        ledger.settle("a", D("1.50"))
        return ledger

    first, second = run(), run()
    assert state(first) == state(second)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.snapshot().cap = D("100")  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.audit_log[0].amount = D("0")  # type: ignore[misc]
