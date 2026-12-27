from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d27o9a_017 import (
    DuplicateReservationError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def balances(ledger):
    return tuple(ledger.snapshot().to_dict().values())


def test_initial_snapshot():
    ledger = WorkflowCostLedger("10")
    assert ledger.snapshot().to_dict() == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "0.00",
        "available": "10.00",
    }
    assert ledger.released == Decimal("0.00")
    assert ledger.audit_log() == ()


@pytest.mark.parametrize(
    ("raw", "cents"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), (3, "3.00")],
)
def test_exact_cent_rounding(raw, cents):
    ledger = WorkflowCostLedger("10")
    assert str(ledger.reserve("a", raw).amount) == cents


@pytest.mark.parametrize("cap", ["10.005", "10.009"])
def test_sub_cent_cap_is_rounded_down(cap):
    ledger = WorkflowCostLedger(cap)
    assert ledger.snapshot().cap == Decimal("10.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", "10.01")
    ledger.reserve("a", "10.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "10.01")
    assert balances(ledger) == ("10.00", "10.00", "0.00", "0.00")


def test_sums_are_exact():
    ledger = WorkflowCostLedger("0.30")
    ledger.reserve("a", "0.10")
    ledger.reserve("b", "0.20")
    assert balances(ledger) == ("0.30", "0.30", "0.00", "0.00")


def test_caller_context_does_not_round_balances():
    ledger = WorkflowCostLedger("123456.78")
    with localcontext() as context:
        context.prec = 3
        ledger.reserve("a", "1000.01")
        ledger.settle("a", "0.02")
        assert balances(ledger) == ("123456.78", "0.00", "0.02", "123456.76")
    assert ledger.released == Decimal("999.99")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6")
    entry = ledger.settle("a", "2.255")
    assert entry.amount == Decimal("2.26")
    assert entry.released == Decimal("3.74")
    assert ledger.released == Decimal("3.74")
    assert balances(ledger) == ("10.00", "0.00", "2.26", "7.74")


def test_overrun_within_available_is_charged():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    entry = ledger.settle("a", "10")
    assert entry.released == Decimal("0.00")
    assert balances(ledger) == ("10.00", "0.00", "10.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_stays_open():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "5.01")
    assert balances(ledger) == ("10.00", "9.00", "0.00", "1.00")
    assert len(ledger.audit_log()) == 2
    ledger.settle("a", "5.00")
    assert balances(ledger) == ("10.00", "5.00", "5.00", "0.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "3")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "2.01")
    assert balances(ledger) == ("5.00", "3.00", "0.00", "2.00")
    assert len(ledger.audit_log()) == 1
    ledger.reserve("b", "2")
    assert balances(ledger) == ("5.00", "5.00", "0.00", "0.00")


def test_invalid_transitions():
    ledger = WorkflowCostLedger("5")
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


@pytest.mark.parametrize("bad", ["-1", "-0.001", -1, "NaN", "Infinity", "abc"])
def test_invalid_amount_values(bad):
    with pytest.raises(ValueError):
        WorkflowCostLedger(bad)
    ledger = WorkflowCostLedger("5")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert balances(ledger) == ("5.00", "1.00", "0.00", "4.00")


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)
    with pytest.raises(TypeError):
        WorkflowCostLedger("5").reserve("a", bad)


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError)])
def test_invalid_step_id(step_id, error):
    with pytest.raises(error):
        WorkflowCostLedger("5").reserve(step_id, "1")


def test_zero_amounts_are_allowed():
    ledger = WorkflowCostLedger("0")
    assert str(ledger.reserve("a", "-0").amount) == "0.00"
    ledger.settle("a", 0)
    assert balances(ledger) == ("0.00", "0.00", "0.00", "0.00")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "4")
        ledger.reserve("a", "3")
        ledger.settle("b", "1.50")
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
        "amount": "1.50",
        "released": "2.50",
        "balance": {"cap": "10.00", "reserved": "3.00", "settled": "1.50", "available": "5.50"},
    }
