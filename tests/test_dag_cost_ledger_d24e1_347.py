from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d24e1_347 import (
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


def test_new_ledger_snapshot():
    ledger = WorkflowCostLedger(10)
    assert _balances(ledger) == _expected("10.00", "0.00", "0.00", "10.00")
    assert ledger.released_usd == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    "raw, rounded",
    [("0.005", "0.01"), ("0.004", "0.00"), ("2.675", "2.68"), ("1.0049", "1.00"), ("-0", "0.00")],
)
def test_exact_cent_rounding(raw, rounded):
    ledger = WorkflowCostLedger("10")
    assert str(ledger.reserve("a", raw).amount) == rounded


def test_repeated_cents_have_no_drift():
    ledger = WorkflowCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, Decimal("0.10"))
        ledger.settle(step, "0.10")
    assert _balances(ledger) == _expected("0.30", "0.00", "0.30", "0.00")


def test_arithmetic_ignores_caller_context():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("12345.67")
        ledger.reserve("a", "0.01")
        assert _balances(ledger) == _expected("12345.67", "0.01", "0.00", "12345.66")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    entry = ledger.settle("a", "2.25")
    assert entry.released == Decimal("3.75")
    assert ledger.released_usd == Decimal("3.75")
    assert _balances(ledger) == _expected("10.00", "0.00", "2.25", "7.75")


def test_overage_within_available_is_charged():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    entry = ledger.settle("a", "7")
    assert entry.released == Decimal("0.00")
    assert _balances(ledger) == _expected("10.00", "3.00", "7.00", "0.00")


def test_overage_past_cap_is_refused_without_changes():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    before = (ledger.snapshot(), ledger.audit_log)
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "7.01")
    assert (ledger.snapshot(), ledger.audit_log) == before
    ledger.settle("a", "4")


def test_over_budget_reservation_is_refused():
    ledger = WorkflowCostLedger("5.00")
    ledger.reserve("a", "3.00")
    ledger.settle("a", "3.00")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "2.01")
    assert len(ledger.audit_log) == 2
    ledger.reserve("b", "2.00")
    assert _balances(ledger) == _expected("5.00", "2.00", "3.00", "0.00")


def test_duplicate_reservation_open_or_settled():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")


def test_settle_unreserved_or_twice():
    ledger = WorkflowCostLedger("5")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "0")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "0")
    assert issubclass(UnreservedStepError, LedgerError)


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
    assert len(ledger.audit_log) == 1


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)
    with pytest.raises(TypeError):
        WorkflowCostLedger("5").reserve("a", bad)


@pytest.mark.parametrize("step_id, error", [("", ValueError), (1, TypeError)])
def test_invalid_step_id(step_id, error):
    ledger = WorkflowCostLedger("5")
    with pytest.raises(error):
        ledger.reserve(step_id, "1")
    with pytest.raises(error):
        ledger.settle(step_id, "1")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "5")
        ledger.settle("b", "1.50")
        return [entry.to_dict() for entry in ledger.audit_log]

    log = run()
    assert log == run()
    assert [(e["sequence"], e["action"], e["step_id"]) for e in log] == [
        (1, "reserve", "a"),
        (2, "reserve", "b"),
        (3, "settle", "b"),
    ]
    assert log[-1] == {
        "sequence": 3,
        "action": "settle",
        "step_id": "b",
        "amount": "1.50",
        "released": "3.50",
        "reserved": "4.00",
        "settled": "1.50",
        "available": "4.50",
    }
