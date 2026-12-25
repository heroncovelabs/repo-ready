from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d25o5_053 import (
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def _balances(ledger):
    return tuple(ledger.snapshot().to_dict().values())


def test_new_ledger_snapshot():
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
    ("raw", "rounded"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), (3, "3.00")],
)
def test_exact_cent_rounding(raw, rounded):
    entry = WorkflowCostLedger("10").reserve("a", raw)
    assert str(entry.amount) == rounded


def test_cent_sums_are_exact():
    ledger = WorkflowCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
    assert _balances(ledger) == ("0.30", "0.30", "0.00", "0.00")


def test_results_ignore_caller_decimal_context():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("12345.67")
        ledger.reserve("a", "0.01")
        assert _balances(ledger) == ("12345.67", "0.01", "0.00", "12345.66")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "4.00")
    entry = ledger.settle("a", "1.25")
    assert entry.released == Decimal("2.75")
    assert ledger.released == Decimal("2.75")
    assert _balances(ledger) == ("10.00", "0.00", "1.25", "8.75")


def test_zero_charge_releases_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", "0").released == Decimal("5.00")
    assert _balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "4.01")
    assert _balances(ledger) == ("10.00", "6.00", "0.00", "4.00")
    assert len(ledger.audit_log()) == 1
    ledger.reserve("b", "4.00")
    assert _balances(ledger) == ("10.00", "10.00", "0.00", "0.00")


def test_overrun_within_available_is_settled():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    assert ledger.settle("a", "5").released == Decimal("0.00")
    assert _balances(ledger) == ("10.00", "5.00", "5.00", "0.00")


def test_overrun_past_cap_is_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "5.01")
    assert _balances(ledger) == ("10.00", "9.00", "0.00", "1.00")
    assert len(ledger.audit_log()) == 2
    ledger.settle("a", "4")


@pytest.mark.parametrize("settle_first", [False, True])
def test_duplicate_reservation_is_refused(settle_first):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    if settle_first:
        ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")


def test_invalid_settlements_are_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("missing", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert len(ledger.audit_log()) == 2
    assert issubclass(UnreservedStepError, LedgerError)


@pytest.mark.parametrize("bad", ["-0.01", "-0.001", -1, "NaN", "Infinity", "abc"])
def test_bad_amount_values_are_refused(bad):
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
def test_bad_amount_types_are_refused(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)


def test_bad_step_ids_are_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("", "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_audit_log_is_ordered_and_deterministic():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "3")
    ledger.settle("a", "2")
    assert [entry.to_dict() for entry in ledger.audit_log()] == [
        {
            "sequence": 1,
            "action": "reserve",
            "step_id": "a",
            "amount": "3.00",
            "released": "0.00",
            "balance": {
                "cap": "10.00",
                "reserved": "3.00",
                "settled": "0.00",
                "available": "7.00",
            },
        },
        {
            "sequence": 2,
            "action": "settle",
            "step_id": "a",
            "amount": "2.00",
            "released": "1.00",
            "balance": {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "2.00",
                "available": "8.00",
            },
        },
    ]
