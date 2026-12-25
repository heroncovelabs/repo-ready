from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d25o3_192 import (
    BudgetExceededError,
    DuplicateReservationError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def _balances(ledger):
    return ledger.snapshot().to_dict()


def _state(ledger):
    return ledger.snapshot(), ledger.released, ledger.audit_log


def test_new_ledger_snapshot():
    ledger = WorkflowCostLedger("10")
    assert _balances(ledger) == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "0.00",
        "available": "10.00",
    }
    assert ledger.released == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    "raw, expected",
    [("0.005", "0.01"), ("0.0049", "0.00"), ("2.675", "2.68"), ("1.004", "1.00"), (3, "3.00")],
)
def test_exact_cent_rounding(raw, expected):
    ledger = WorkflowCostLedger("100")
    assert str(ledger.reserve("a", raw).amount) == expected
    assert str(ledger.settle("a", raw).amount) == expected
    assert _balances(ledger)["settled"] == expected


def test_cent_sums_are_exact():
    ledger = WorkflowCostLedger(Decimal("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
    assert ledger.snapshot().available == Decimal("0.00")


def test_ambient_decimal_context_does_not_affect_results():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("12345.67")
        ledger.reserve("a", "0.01")
        assert _balances(ledger)["available"] == "12345.66"


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    entry = ledger.settle("a", "2.25")
    assert entry.released == Decimal("3.75")
    assert ledger.released == Decimal("3.75")
    assert _balances(ledger) == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "2.25",
        "available": "7.75",
    }


def test_zero_charge_releases_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", "-0").to_dict()["amount"] == "0.00"
    assert ledger.released == Decimal("5.00")
    assert ledger.snapshot().available == Decimal("5.00")


def test_overage_within_available_is_charged():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    entry = ledger.settle("a", "7")
    assert entry.released == Decimal("0.00")
    assert _balances(ledger) == {
        "cap": "10.00",
        "reserved": "3.00",
        "settled": "7.00",
        "available": "0.00",
    }


def test_overage_past_cap_is_refused_and_hold_kept():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    before = _state(ledger)
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "7.01")
    assert _state(ledger) == before
    ledger.settle("a", "4")


def test_over_budget_reservation_is_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "9.99")
    before = _state(ledger)
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "0.02")
    assert _state(ledger) == before
    ledger.reserve("b", "0.01")
    assert ledger.snapshot().available == Decimal("0.00")


def test_duplicate_reservation_is_refused_before_and_after_settlement():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    before = _state(ledger)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert _state(ledger) == before


def test_settling_unreserved_or_settled_step_is_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    before = _state(ledger)
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert _state(ledger) == before


def test_errors_share_a_base_class():
    for error in (BudgetExceededError, DuplicateReservationError, UnreservedStepError):
        assert issubclass(error, LedgerError)
    assert issubclass(LedgerError, ValueError)


@pytest.mark.parametrize("bad", ["-1", "-0.001", -1, "NaN", "Infinity", "abc"])
def test_invalid_amount_values(bad):
    with pytest.raises(ValueError):
        WorkflowCostLedger(bad)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    before = _state(ledger)
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert _state(ledger) == before


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)
    with pytest.raises(TypeError):
        WorkflowCostLedger("10").reserve("a", bad)


@pytest.mark.parametrize("bad, error", [("", ValueError), (1, TypeError)])
def test_invalid_step_id(bad, error):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(error):
        ledger.reserve(bad, "1")
    with pytest.raises(error):
        ledger.settle(bad, "1")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "4")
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
    assert log[-1] == {
        "sequence": 3,
        "action": "settle",
        "step_id": "b",
        "amount": "1.50",
        "released": "2.50",
        "reserved": "2.00",
        "settled": "1.50",
        "available": "6.50",
    }
