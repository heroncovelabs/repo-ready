from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d25o5_092 import (
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
)


def balances(ledger):
    return ledger.snapshot().to_dict()


def test_initial_snapshot():
    ledger = WorkflowCostLedger("10")
    assert balances(ledger) == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "0.00",
        "available": "10.00",
    }
    assert ledger.audit_log() == ()
    assert ledger.released_usd == Decimal("0")


@pytest.mark.parametrize(
    ("given", "expected"),
    [("0.005", "0.01"), ("0.004", "0.00"), ("2.675", "2.68"), ("1.0049", "1.00"), (3, "3.00")],
)
def test_amounts_round_half_up_to_cents(given, expected):
    ledger = WorkflowCostLedger("10")
    assert str(ledger.reserve("a", given).amount) == expected
    assert str(ledger.settle("a", given).amount) == expected


def test_cap_rounds_down_to_cents():
    ledger = WorkflowCostLedger("10.009")
    assert balances(ledger)["cap"] == "10.00"
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", "10.009")


def test_cent_sums_are_exact_under_low_caller_precision():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("1000.00")
        ledger.reserve("a", "999.99")
        ledger.reserve("b", "0.01")
        assert balances(ledger)["reserved"] == "1000.00"
        assert balances(ledger)["available"] == "0.00"


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    entry = ledger.settle("a", "2.25")
    assert entry.released == Decimal("3.75")
    assert ledger.released_usd == Decimal("3.75")
    assert balances(ledger) == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "2.25",
        "available": "7.75",
    }


def test_released_total_accumulates_including_full_refund():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.settle("a", "0")
    ledger.reserve("b", "3")
    ledger.settle("b", "1")
    assert ledger.released_usd == Decimal("6.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "7")
    before = (ledger.snapshot(), ledger.audit_log())
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    assert (ledger.snapshot(), ledger.audit_log()) == before
    ledger.reserve("b", "3.00")
    assert balances(ledger)["available"] == "0.00"


def test_settlement_above_hold_uses_available_balance():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "5.01")
    assert len(ledger.audit_log()) == 2
    entry = ledger.settle("a", "5.00")
    assert entry.released == Decimal("0")
    assert balances(ledger) == {
        "cap": "10.00",
        "reserved": "5.00",
        "settled": "5.00",
        "available": "0.00",
    }


def test_duplicate_reservation_is_refused_before_and_after_settlement():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert len(ledger.audit_log()) == 2


def test_invalid_transitions():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    assert balances(ledger)["settled"] == "1.00"
    assert issubclass(InvalidTransitionError, LedgerError)


@pytest.mark.parametrize("bad", ["-1", "-0.001", -5, "NaN", "Infinity", "abc", "1E+200"])
def test_invalid_amount_values(bad):
    with pytest.raises(ValueError):
        WorkflowCostLedger(bad)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert len(ledger.audit_log()) == 1


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)
    with pytest.raises(TypeError):
        WorkflowCostLedger("10").reserve("a", bad)


def test_invalid_step_ids():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("", "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = WorkflowCostLedger("5")
        ledger.reserve("b", "2")
        ledger.reserve("a", "1")
        ledger.settle("b", "1.5")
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
        "released": "0.50",
        "balance": {"cap": "5.00", "reserved": "1.00", "settled": "1.50", "available": "2.50"},
    }
