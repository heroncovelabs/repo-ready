from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_m23_c11 import (
    DuplicateReservationError,
    InvalidAmountError,
    OverBudgetError,
    UnknownStepError,
    WorkflowCostLedger,
)

def test_amounts_are_rounded_to_exact_cents() -> None:
    ledger = WorkflowCostLedger("10.005")
    snapshot = ledger.reserve("extract", "1.005")

    assert ledger.workflow_cap_usd == Decimal("10.01")
    assert snapshot.reserved == Decimal("1.01")
    assert snapshot.available == Decimal("9.00")

def test_settlement_releases_partial_reservation_refund() -> None:
    ledger = WorkflowCostLedger("10.00")

    ledger.reserve("compile", "4.00")
    snapshot = ledger.settle("compile", "2.35")

    assert snapshot.cap == Decimal("10.00")
    assert snapshot.reserved == Decimal("0.00")
    assert snapshot.settled == Decimal("2.35")
    assert snapshot.available == Decimal("7.65")
    assert ledger.released_usd == Decimal("1.65")

    entry = ledger.audit_log[-1]
    assert entry.action == "settle"
    assert entry.amount == Decimal("2.35")
    assert entry.released == Decimal("1.65")

def test_over_budget_reservation_is_refused_without_mutation() -> None:
    ledger = WorkflowCostLedger("5.00")
    ledger.reserve("first", "3.00")

    with pytest.raises(OverBudgetError):
        ledger.reserve("second", "2.01")

    assert ledger.snapshot().reserved == Decimal("3.00")
    assert len(ledger.audit_log) == 1

@pytest.mark.parametrize("amount", ["-0.01", Decimal("-1"), "-NaN"])
def test_negative_or_non_finite_amounts_are_rejected(amount) -> None:
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger("10.00").reserve("step", amount)

def test_invalid_transitions_are_rejected() -> None:
    ledger = WorkflowCostLedger("10.00")

    with pytest.raises(UnknownStepError):
        ledger.settle("missing", "1.00")

    ledger.reserve("step", "2.00")

    with pytest.raises(DuplicateReservationError):
        ledger.reserve("step", "1.00")

    with pytest.raises(OverBudgetError):
        ledger.settle("step", "2.01")

    assert ledger.snapshot().reserved == Decimal("2.00")

def test_audit_entries_are_ordered_and_snapshots_are_deterministic() -> None:
    ledger = WorkflowCostLedger("10.00")

    ledger.reserve("a", "2.00")
    ledger.reserve("b", "3.00")
    ledger.settle("a", "1.25")

    assert [entry.sequence for entry in ledger.audit_log] == [1, 2, 3]
    assert [entry.action for entry in ledger.audit_log] == [
        "reserve",
        "reserve",
        "settle",
    ]
    assert ledger.snapshot().as_dict() == {
        "cap": Decimal("10.00"),
        "reserved": Decimal("3.00"),
        "settled": Decimal("1.25"),
        "available": Decimal("5.75"),
    }
