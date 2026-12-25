import dataclasses
from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_d25o1_121 import (
    BalanceSnapshot,
    BudgetExceededError,
    DuplicateReservationError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def balances(ledger: WorkflowCostLedger) -> tuple[str, str, str, str]:
    snap = ledger.snapshot().to_dict()
    return snap["cap"], snap["reserved"], snap["settled"], snap["available"]


def test_new_ledger_snapshot():
    ledger = WorkflowCostLedger("10")
    assert ledger.snapshot() == BalanceSnapshot(
        Decimal("10.00"), Decimal("0.00"), Decimal("0.00"), Decimal("10.00")
    )
    assert balances(ledger) == ("10.00", "0.00", "0.00", "10.00")
    assert ledger.released_usd == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("0.004", "0.00"), ("0.005", "0.01"), ("1.015", "1.02"), ("2.675", "2.68"), (3, "3.00")],
)
def test_exact_cent_rounding(amount, expected):
    entry = WorkflowCostLedger("10").reserve("a", amount)
    assert str(entry.amount) == expected
    assert str(entry.balance.reserved) == expected


def test_repeated_cents_do_not_drift():
    ledger = WorkflowCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
        ledger.settle(step, "0.10")
    assert balances(ledger) == ("0.30", "0.00", "0.30", "0.00")


def test_results_ignore_caller_decimal_context():
    with localcontext() as context:
        context.prec = 3
        ledger = WorkflowCostLedger("12345.67")
        ledger.reserve("a", "0.01")
        assert balances(ledger) == ("12345.67", "0.01", "0.00", "12345.66")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "4.00")
    entry = ledger.settle("a", "2.50")
    assert str(entry.amount) == "2.50"
    assert str(entry.released) == "1.50"
    assert str(ledger.released_usd) == "1.50"
    assert balances(ledger) == ("10.00", "0.00", "2.50", "7.50")


def test_zero_settlement_releases_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    assert str(ledger.settle("a", 0).released) == "5.00"
    assert balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_overage_within_available_is_charged():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    entry = ledger.settle("a", "7")
    assert str(entry.released) == "0.00"
    assert balances(ledger) == ("10.00", "3.00", "7.00", "0.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "4.01")
    assert balances(ledger) == ("10.00", "6.00", "0.00", "4.00")
    assert len(ledger.audit_log) == 1
    # A refused step was never reserved, so it may try again with less.
    ledger.reserve("b", "4")
    assert balances(ledger) == ("10.00", "10.00", "0.00", "0.00")


def test_over_budget_settlement_keeps_hold_open():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "6")
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "4.01")
    assert balances(ledger) == ("10.00", "10.00", "0.00", "0.00")
    assert len(ledger.audit_log) == 2
    ledger.settle("a", "4")
    assert balances(ledger) == ("10.00", "6.00", "4.00", "0.00")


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
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert balances(ledger) == ("10.00", "0.00", "1.00", "9.00")
    assert len(ledger.audit_log) == 2


@pytest.mark.parametrize("error", [BudgetExceededError, DuplicateReservationError, UnreservedStepError])
def test_errors_share_a_value_error_base(error):
    assert issubclass(error, LedgerError)
    assert issubclass(error, ValueError)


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
    assert balances(ledger) == ("10.00", "1.00", "0.00", "9.00")


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_amount_types(bad):
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)
    with pytest.raises(TypeError):
        WorkflowCostLedger("10").reserve("a", bad)


def test_negative_zero_is_plain_zero():
    assert str(WorkflowCostLedger("-0").snapshot().cap) == "0.00"


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError), (None, TypeError)])
def test_invalid_step_id(step_id, error):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(error):
        ledger.reserve(step_id, "1")
    with pytest.raises(error):
        ledger.settle(step_id, "1")


def test_audit_log_is_ordered_and_deterministic():
    def run() -> list[dict]:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("b", "3")
        ledger.reserve("a", "2")
        ledger.settle("b", "1.25")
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
        "amount": "1.25",
        "released": "1.75",
        "balance": {"cap": "10.00", "reserved": "2.00", "settled": "1.25", "available": "6.75"},
    }


def test_records_are_immutable():
    ledger = WorkflowCostLedger("10")
    entry = ledger.reserve("a", "1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.amount = Decimal("2")  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.balance.cap = Decimal("2")  # type: ignore[misc]
