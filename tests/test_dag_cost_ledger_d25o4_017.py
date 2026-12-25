from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d25o4_017 import (
    BudgetExceededError,
    DuplicateReservationError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def _balances(ledger):
    return ledger.snapshot().to_dict()


def _expected(cap, reserved, settled, available):
    return {"cap": cap, "reserved": reserved, "settled": settled, "available": available}


def test_new_ledger_is_empty():
    ledger = WorkflowCostLedger(10)
    assert _balances(ledger) == _expected("10.00", "0.00", "0.00", "10.00")
    assert ledger.released == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("amount", "rounded"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.674999", "2.67")],
)
def test_amounts_round_half_up_to_cents(amount, rounded):
    ledger = WorkflowCostLedger("10")
    assert str(ledger.reserve("a", amount).reserved_amount) == rounded
    assert str(ledger.settle("a", amount).charged_amount) == rounded


def test_cap_rounds_down_to_cents():
    ledger = WorkflowCostLedger("10.009")
    assert _balances(ledger)["cap"] == "10.00"
    with pytest.raises(BudgetExceededError):
        ledger.reserve("a", "10.01")


def test_cent_sums_are_exact():
    ledger = WorkflowCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
        ledger.settle(step, "0.10")
    assert _balances(ledger) == _expected("0.30", "0.00", "0.30", "0.00")


def test_results_ignore_caller_decimal_context():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("12345.67")
        ledger.reserve("a", "12000.01")
    assert _balances(ledger) == _expected("12345.67", "12000.01", "0.00", "345.66")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    entry = ledger.settle("a", "2.25")
    assert entry.released_amount == Decimal("3.75")
    assert ledger.released == Decimal("3.75")
    assert _balances(ledger) == _expected("10.00", "0.00", "2.25", "7.75")


def test_zero_charge_releases_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", 0).released_amount == Decimal("5.00")
    assert _balances(ledger) == _expected("5.00", "0.00", "0.00", "5.00")


def test_charge_above_hold_within_cap():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    entry = ledger.settle("a", "7")
    assert entry.released_amount == Decimal("0.00")
    assert _balances(ledger) == _expected("10.00", "3.00", "7.00", "0.00")


def test_charge_above_cap_is_refused_and_hold_stays_open():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "7.01")
    assert _balances(ledger) == _expected("10.00", "7.00", "0.00", "3.00")
    assert len(ledger.audit_log) == 2
    ledger.settle("a", "4")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6")
    ledger.settle("a", "5")
    ledger.reserve("b", "4")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("c", "1.01")
    assert _balances(ledger) == _expected("10.00", "4.00", "5.00", "1.00")
    assert len(ledger.audit_log) == 3
    ledger.reserve("c", "1.00")
    assert _balances(ledger)["available"] == "0.00"


@pytest.mark.parametrize("settle_first", [False, True])
def test_duplicate_reservation_is_refused(settle_first):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    if settle_first:
        ledger.settle("a", "1")
    before = ledger.snapshot()
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert ledger.snapshot() == before


def test_settling_unreserved_or_settled_step_is_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert len(ledger.audit_log) == 2


def test_ledger_errors_are_value_errors():
    for error in (BudgetExceededError, DuplicateReservationError, UnreservedStepError):
        assert issubclass(error, LedgerError)
    assert issubclass(LedgerError, ValueError)


@pytest.mark.parametrize("bad", ["-1", "-0.001", -5, "NaN", "Infinity", "abc", "1e200"])
def test_invalid_values_are_rejected(bad):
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
def test_invalid_amount_types_are_rejected(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(TypeError):
        ledger.settle("a", bad)


def test_non_string_step_id_is_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve(1, "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_negative_zero_is_normalized():
    assert _balances(WorkflowCostLedger("-0"))["cap"] == "0.00"


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "3")
        ledger.reserve("a", "2")
        ledger.settle("b", "1.50")
        return [entry.to_dict() for entry in ledger.audit_log]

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
        "reserved_amount": "3.00",
        "charged_amount": "1.50",
        "released_amount": "1.50",
        "balance": _expected("10.00", "2.00", "1.50", "6.50"),
    }
