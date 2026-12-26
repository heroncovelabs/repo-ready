from decimal import Decimal, Inexact, ROUND_DOWN, localcontext

import pytest

from repo_ready.dag_cost_ledger_d26o7c_165 import (
    BalanceSnapshot,
    BudgetExceededError,
    WorkflowCostLedger,
)

D = Decimal

def test_exact_cent_rounding_is_independent_of_decimal_context() -> None:
    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        context.traps[Inexact] = True

        ledger = WorkflowCostLedger("123456789012345678901234567890.005")
        hold = ledger.reserve("extract", D("2.675"))
        charge = ledger.settle("extract", "1.004")

        assert hold.reserved_usd == D("2.68")
        assert charge.actual_usd == D("1.00")
        assert charge.actual_usd.as_tuple().exponent == -2
        assert charge.released_usd == D("1.68")
        assert ledger.snapshot() == BalanceSnapshot(
            D("123456789012345678901234567890.01"),
            D("0.00"),
            D("1.00"),
            D("123456789012345678901234567889.01"),
        )

def test_partial_refunds_and_deterministic_audit_order() -> None:
    ledger = WorkflowCostLedger("10.00")
    initial = ledger.snapshot()
    extract = ledger.reserve("extract", "6.00")
    transform = ledger.reserve("transform", "4.00")
    refund = ledger.settle("extract", "2.25")
    publish = ledger.reserve("publish", "3.75")
    final_charge = ledger.settle("transform", "4.00")

    assert initial == BalanceSnapshot(D("10.00"), D("0.00"), D("0.00"), D("10.00"))
    assert transform.balance.available == D("0.00")
    assert refund.released_usd == D("3.75")
    assert refund.balance == BalanceSnapshot(D("10.00"), D("4.00"), D("2.25"), D("3.75"))
    assert final_charge.released_usd == D("0.00")
    assert ledger.snapshot() == BalanceSnapshot(D("10.00"), D("3.75"), D("6.25"), D("0.00"))
    assert ledger.step("extract") == refund
    assert ledger.audit_log == (extract, transform, refund, publish, final_charge)
    assert [(entry.sequence, entry.action, entry.step_id) for entry in ledger.audit_log] == [
        (1, "reserve", "extract"),
        (2, "reserve", "transform"),
        (3, "settle", "extract"),
        (4, "reserve", "publish"),
        (5, "settle", "transform"),
    ]

def test_over_budget_operations_are_atomic_and_preserve_other_holds() -> None:
    ledger = WorkflowCostLedger(10)
    first = ledger.reserve("first", 4)
    second = ledger.reserve("second", 5)
    before = ledger.snapshot()

    with pytest.raises(BudgetExceededError):
        ledger.reserve("third", "1.01")
    with pytest.raises(BudgetExceededError):
        ledger.settle("first", "5.01")

    assert ledger.snapshot() == before
    assert ledger.audit_log == (first, second)
    assert ledger.step("first") == first

    charge = ledger.settle("first", "5.00")
    assert charge.sequence == 3
    assert charge.released_usd == D("0.00")
    assert ledger.snapshot() == BalanceSnapshot(D("10.00"), D("5.00"), D("5.00"), D("0.00"))

@pytest.mark.parametrize("amount", ["-0.001", -1, "NaN", "Infinity", "not money"])
def test_invalid_amounts_do_not_mutate_ledger(amount: str | int) -> None:
    with pytest.raises(ValueError):
        WorkflowCostLedger(amount)

    ledger = WorkflowCostLedger(2)
    hold = ledger.reserve("first", 1)
    with pytest.raises(ValueError):
        ledger.reserve("second", amount)
    with pytest.raises(ValueError):
        ledger.settle("first", amount)

    assert ledger.audit_log == (hold,)
    assert ledger.snapshot() == hold.balance

@pytest.mark.parametrize("amount", [0.1, True])
def test_inexact_or_boolean_input_is_rejected(amount: float | bool) -> None:
    with pytest.raises(TypeError):
        WorkflowCostLedger(amount)

def test_invalid_transitions_including_duplicate_after_zero_settlement() -> None:
    ledger = WorkflowCostLedger(2)
    with pytest.raises(ValueError, match="no reservation"):
        ledger.settle("missing", 0)
    with pytest.raises(ValueError, match="nonblank"):
        ledger.reserve(" ", 0)
    assert ledger.audit_log == ()

    hold = ledger.reserve("first", 2)
    with pytest.raises(ValueError, match="already has a reservation"):
        ledger.reserve("first", 0)
    charge = ledger.settle("first", 0)
    assert charge.released_usd == D("2.00")

    with pytest.raises(ValueError, match="already settled"):
        ledger.settle("first", 0)
    with pytest.raises(ValueError, match="already has a reservation"):
        ledger.reserve("first", 0)

    assert ledger.audit_log == (hold, charge)
    assert ledger.snapshot() == BalanceSnapshot(D("2.00"), D("0.00"), D("0.00"), D("2.00"))

def test_zero_hold_is_a_reservation() -> None:
    ledger = WorkflowCostLedger(0)
    ledger.reserve("free", 0)
    entry = ledger.settle("free", 0)

    assert entry.actual_usd == D("0.00")
    assert entry.released_usd == D("0.00")
    assert ledger.snapshot() == BalanceSnapshot(D("0.00"), D("0.00"), D("0.00"), D("0.00"))
