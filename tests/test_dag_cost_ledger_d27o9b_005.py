from decimal import ROUND_DOWN, Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d27o9b_005 import (
    BalanceSnapshot,
    BudgetExceededError,
    WorkflowCostLedger,
)

def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        available=Decimal(available),
    )

def test_rounds_to_exact_cents_independently_of_decimal_context() -> None:
    with localcontext() as context:
        context.prec = 1
        context.rounding = ROUND_DOWN
        ledger = WorkflowCostLedger("9.995")
        first = ledger.reserve("build", Decimal("1.005"))
        ledger.reserve("check", "0.0049")
        charge = ledger.settle("build", "0.995")

    assert first.reserved_usd.as_tuple() == Decimal("1.01").as_tuple()
    assert charge.actual_usd.as_tuple() == Decimal("1.00").as_tuple()
    assert charge.released_usd == Decimal("0.01")
    assert ledger.snapshot() == balance("10.00", "0.00", "1.00", "9.00")

def test_partial_refund_can_fund_another_step_and_audit_is_ordered() -> None:
    ledger = WorkflowCostLedger(10)
    initial = ledger.snapshot()
    build = ledger.reserve("build", "6.00")
    test = ledger.reserve("test", "4.00")
    saved_log = ledger.audit_log

    settled_build = ledger.settle("build", "3.75")
    assert settled_build.reserved_usd == Decimal("6.00")
    assert settled_build.actual_usd == Decimal("3.75")
    assert settled_build.released_usd == Decimal("2.25")
    assert settled_build.balance == balance("10.00", "4.00", "3.75", "2.25")

    publish = ledger.reserve("publish", "2.25")
    settled_test = ledger.settle("test", "4.00")
    assert settled_test.released_usd == Decimal("0.00")
    assert ledger.snapshot() == balance("10.00", "2.25", "7.75", "0.00")
    assert ledger.audit_log == (build, test, settled_build, publish, settled_test)
    assert [(e.sequence, e.action, e.step_id) for e in ledger.audit_log] == [
        (1, "reserve", "build"),
        (2, "reserve", "test"),
        (3, "settle", "build"),
        (4, "reserve", "publish"),
        (5, "settle", "test"),
    ]
    assert initial == balance("10.00", "0.00", "0.00", "10.00")
    assert saved_log == (build, test)
    assert test.balance == balance("10.00", "10.00", "0.00", "0.00")

def test_over_budget_reservation_and_settlement_preserve_state() -> None:
    ledger = WorkflowCostLedger("0.30")
    ledger.reserve("a", "0.10")
    ledger.reserve("b", "0.10")
    before = ledger.snapshot(), ledger.audit_log

    with pytest.raises(BudgetExceededError):
        ledger.reserve("c", "0.11")
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "0.21")
    assert (ledger.snapshot(), ledger.audit_log) == before

    # An overage can spend available funds, but not another step's hold.
    settled = ledger.settle("a", "0.20")
    assert settled.sequence == 3
    assert settled.released_usd == Decimal("0.00")
    assert ledger.snapshot() == balance("0.30", "0.10", "0.20", "0.00")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("c", "0.01")

    # Settling for zero releases the entire hold.
    assert ledger.settle("b", "0").released_usd == Decimal("0.10")
    ledger.reserve("c", "0.10")
    assert ledger.snapshot() == balance("0.30", "0.10", "0.20", "0.00")

@pytest.mark.parametrize("amount", ["-0.001", "NaN", "Infinity", "not money"])
def test_invalid_amounts_are_rejected_without_mutation(amount: str) -> None:
    with pytest.raises(ValueError):
        WorkflowCostLedger(amount)
    ledger = WorkflowCostLedger(5)
    ledger.reserve("valid", 2)
    before = ledger.snapshot(), ledger.audit_log

    with pytest.raises(ValueError):
        ledger.reserve("invalid", amount)
    with pytest.raises(ValueError):
        ledger.settle("valid", amount)
    assert (ledger.snapshot(), ledger.audit_log) == before

@pytest.mark.parametrize("amount", [0.1, True])
def test_float_and_boolean_amounts_are_rejected(amount: object) -> None:
    with pytest.raises(TypeError):
        WorkflowCostLedger(amount)

def test_invalid_step_transitions_do_not_create_audit_entries() -> None:
    ledger = WorkflowCostLedger(0)
    before = ledger.snapshot(), ledger.audit_log
    with pytest.raises(ValueError):
        ledger.settle("missing", 0)
    with pytest.raises(ValueError):
        ledger.reserve(" ", 0)
    assert (ledger.snapshot(), ledger.audit_log) == before

    ledger.reserve("step", 0)
    with pytest.raises(ValueError):
        ledger.reserve("step", 0)
    assert ledger.settle("step", 0).sequence == 2

    before = ledger.snapshot(), ledger.audit_log
    with pytest.raises(ValueError):
        ledger.settle("step", 0)
    with pytest.raises(ValueError):
        ledger.reserve("step", 0)
    assert (ledger.snapshot(), ledger.audit_log) == before
