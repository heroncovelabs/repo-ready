from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d24a6_211 import (
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def balances(ledger):
    return ledger.snapshot().to_dict()


def state(ledger):
    return ledger.snapshot(), ledger.released_usd, ledger.audit_log


def test_new_ledger_snapshot():
    ledger = WorkflowCostLedger("10")

    assert balances(ledger) == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "0.00",
        "available": "10.00",
    }
    assert ledger.released_usd == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.005", "1.01"), ("2.675", "2.68"), (3, "3.00")],
)
def test_amounts_round_half_up_to_cents(amount, expected):
    ledger = WorkflowCostLedger("10")

    assert str(ledger.reserve("a", amount).amount) == expected
    assert str(ledger.settle("a", amount).amount) == expected


def test_cap_rounds_down_to_cents():
    assert balances(WorkflowCostLedger("10.009"))["cap"] == "10.00"


def test_cent_sums_are_exact():
    ledger = WorkflowCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, Decimal("0.10"))

    assert balances(ledger)["available"] == "0.00"


def test_results_ignore_caller_decimal_context():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("12345.67")
        ledger.reserve("a", "10000.01")

        assert balances(ledger)["available"] == "2345.66"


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


def test_zero_charge_releases_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")

    assert ledger.settle("a", "0").released == Decimal("5.00")
    assert balances(ledger)["available"] == "5.00"


def test_overrun_within_available_is_charged():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    entry = ledger.settle("a", "5")

    assert entry.released == Decimal("0.00")
    assert balances(ledger) == {
        "cap": "10.00",
        "reserved": "5.00",
        "settled": "5.00",
        "available": "0.00",
    }


def test_over_budget_reservation_is_refused_without_change():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "7")
    before = state(ledger)

    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")

    assert state(ledger) == before
    ledger.reserve("b", "3.00")
    assert balances(ledger)["available"] == "0.00"


def test_over_budget_settlement_is_refused_and_hold_stays_open():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")
    before = state(ledger)

    with pytest.raises(OverBudgetError):
        ledger.settle("a", "5.01")

    assert state(ledger) == before
    ledger.settle("a", "4")


@pytest.mark.parametrize("settle_first", [False, True])
def test_duplicate_reservation_is_refused(settle_first):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    if settle_first:
        ledger.settle("a", "1")
    before = state(ledger)

    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")

    assert state(ledger) == before


def test_settling_unreserved_or_settled_step_is_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")

    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    before = state(ledger)
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")

    assert state(ledger) == before


@pytest.mark.parametrize("amount", ["-0.001", "-1", -1, "NaN", "Infinity", "abc", "1E+200"])
def test_invalid_values_are_rejected(amount):
    with pytest.raises(ValueError):
        WorkflowCostLedger(amount)

    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", amount)
    ledger.reserve("a", "1")
    with pytest.raises(ValueError):
        ledger.settle("a", amount)
    assert len(ledger.audit_log) == 1


@pytest.mark.parametrize("amount", [1.5, True, None])
def test_non_decimal_types_are_rejected(amount):
    with pytest.raises(TypeError):
        WorkflowCostLedger(amount)

    ledger = WorkflowCostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve("a", amount)


def test_invalid_step_ids_are_rejected():
    ledger = WorkflowCostLedger("10")

    with pytest.raises(ValueError):
        ledger.reserve("", "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_ledger_errors_are_value_errors():
    for error in (OverBudgetError, DuplicateReservationError, UnreservedStepError):
        assert issubclass(error, LedgerError)
    assert issubclass(LedgerError, ValueError)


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
        "amount": "1.50",
        "released": "1.50",
        "balance": {
            "cap": "10.00",
            "reserved": "2.00",
            "settled": "1.50",
            "available": "6.50",
        },
    }
