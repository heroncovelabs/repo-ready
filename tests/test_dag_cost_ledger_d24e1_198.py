from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d24e1_198 import (
    DuplicateReservationError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
    to_cents,
)


def test_cap_is_quantized_to_cents():
    ledger = WorkflowCostLedger("10.005")
    assert ledger.workflow_cap_usd == Decimal("10.01")


def test_to_cents_rounds_half_up_exactly():
    assert to_cents("0.125") == Decimal("0.13")
    assert to_cents("0.124") == Decimal("0.12")
    assert to_cents(3) == Decimal("3.00")
    assert to_cents(Decimal("2.5")) == Decimal("2.50")


def test_reserve_and_settle_partial_refund():
    ledger = WorkflowCostLedger("100.00")
    assert ledger.reserve("a", "40.00") == Decimal("40.00")
    released = ledger.settle("a", "33.335")
    assert released == Decimal("6.66")
    snap = ledger.snapshot()
    assert snap.reserved == Decimal("0.00")
    assert snap.settled == Decimal("33.34")
    assert snap.available == Decimal("66.66")


def test_settle_with_zero_refunds_full_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", "0") == Decimal("5.00")
    assert ledger.snapshot().available == Decimal("5.00")


def test_snapshot_is_deterministic_and_string_formatted():
    ledger = WorkflowCostLedger("20")
    ledger.reserve("a", "7.5")
    ledger.settle("a", "2")
    ledger.reserve("b", "3")
    assert ledger.snapshot().as_dict() == {
        "cap": "20.00",
        "reserved": "3.00",
        "settled": "2.00",
        "available": "15.00",
    }
    assert ledger.snapshot() == ledger.snapshot()


def test_audit_log_is_ordered():
    ledger = WorkflowCostLedger("50")
    ledger.reserve("a", "10")
    ledger.reserve("b", "10")
    ledger.settle("a", "4")
    log = ledger.audit_log
    assert [e.seq for e in log] == [1, 2, 3]
    assert [(e.action, e.step_id) for e in log] == [
        ("reserve", "a"),
        ("reserve", "b"),
        ("settle", "a"),
    ]
    assert log[2].amount == Decimal("4.00")
    assert log[2].released == Decimal("6.00")


def test_over_budget_reservation_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "7")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    assert ledger.snapshot().available == Decimal("3.00")
    assert len(ledger.audit_log) == 1


def test_exact_cap_reservation_allowed():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "10")
    assert ledger.snapshot().available == Decimal("0.00")


def test_settled_spend_counts_against_cap():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "10")
    ledger.settle("a", "10")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "0.01")


def test_settle_above_hold_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "2.01")
    assert ledger.snapshot().reserved == Decimal("2.00")
    assert ledger.snapshot().settled == Decimal("0.00")


def test_duplicate_reservation_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert ledger.snapshot().reserved == Decimal("1.00")


def test_duplicate_reservation_rejected_after_settle():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")


def test_settling_unreserved_step_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("ghost", "1")
    assert ledger.audit_log == ()


def test_double_settle_is_invalid_transition():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "5")
    ledger.settle("a", "3")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    assert ledger.snapshot().settled == Decimal("3.00")


@pytest.mark.parametrize("bad", ["-0.01", "-1", -1, Decimal("-0.5")])
def test_negative_amounts_rejected(bad):
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger(bad)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", bad)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "abc", ""])
def test_non_finite_or_unparseable_amounts_rejected(bad):
    with pytest.raises(InvalidAmountError):
        to_cents(bad)


@pytest.mark.parametrize("bad", [1.5, 0.0, True])
def test_float_and_bool_amounts_rejected(bad):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve("a", bad)
    with pytest.raises(TypeError):
        WorkflowCostLedger(bad)


@pytest.mark.parametrize("bad", ["", None, 3])
def test_invalid_step_id_rejected(bad):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve(bad, "1")


def test_all_errors_are_ledger_errors():
    for exc in (
        InvalidAmountError,
        DuplicateReservationError,
        UnreservedStepError,
        InvalidTransitionError,
        OverBudgetError,
    ):
        assert issubclass(exc, LedgerError)
