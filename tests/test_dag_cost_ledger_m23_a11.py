import dataclasses
from decimal import ROUND_UP, Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_a11 import (
    AuditEntry,
    BalanceSnapshot,
    DuplicateReservationError,
    LedgerError,
    NegativeAmountError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)

D = Decimal


def balance(cap: str, reserved: str, settled: str, available: str) -> BalanceSnapshot:
    return BalanceSnapshot(D(cap), D(reserved), D(settled), D(available))


def state(ledger: WorkflowCostLedger) -> tuple:
    return (ledger.snapshot(), ledger.holds(), ledger.audit_log, ledger.released_usd)


def test_empty_ledger():
    ledger = WorkflowCostLedger(D("10"))
    assert ledger.snapshot() == balance("10.00", "0.00", "0.00", "10.00")
    assert str(ledger.snapshot().cap) == "10.00"
    assert ledger.holds() == ()
    assert ledger.audit_log == ()
    assert ledger.released_usd == D("0.00")


@pytest.mark.parametrize(
    ("raw", "cents"),
    [
        ("0.004", "0.00"),
        ("0.005", "0.01"),
        ("1.005", "1.01"),
        ("2.675", "2.68"),
        ("2.6749999", "2.67"),
        ("3", "3.00"),
        ("-0", "0.00"),
    ],
)
def test_exact_cent_rounding(raw, cents):
    ledger = WorkflowCostLedger(D("10"))
    assert str(ledger.reserve("a", D(raw)).amount) == cents
    assert str(ledger.settle("a", D(raw)).amount) == cents


def test_repeated_cents_do_not_drift():
    ledger = WorkflowCostLedger(D("0.30"))
    for step in ("a", "b", "c"):
        ledger.reserve(step, D("0.10"))
    assert ledger.snapshot() == balance("0.30", "0.30", "0.00", "0.00")


def test_caller_decimal_context_does_not_change_results():
    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_UP
        ledger = WorkflowCostLedger(D("12345.675"))
        ledger.reserve("a", D("1000.005"))
        ledger.settle("a", D("0.01"))
        snapshot = ledger.snapshot()
    assert snapshot == balance("12345.67", "0.00", "0.01", "12345.66")
    assert ledger.released_usd == D("1000.00")


@pytest.mark.parametrize(
    ("raw", "cents"),
    [("10.005", "10.00"), ("10.009999", "10.00"), ("10.01", "10.01"), ("0.009", "0.00")],
)
def test_sub_cent_cap_is_rounded_down(raw, cents):
    ledger = WorkflowCostLedger(D(raw))
    assert str(ledger.snapshot().cap) == cents
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", D(cents) + D("0.01"))
    ledger.reserve("a", D(cents))
    with pytest.raises(OverBudgetError):
        ledger.settle("a", D(cents) + D("0.01"))


def test_partial_refund_on_settlement_and_ordered_audit_log():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("b", D("4.00"))
    ledger.reserve("a", D("5.00"))
    assert ledger.holds() == (("a", D("5.00")), ("b", D("4.00")))
    ledger.settle("b", D("1.25"))
    ledger.settle("a", D("5.00"))

    assert ledger.released_usd == D("2.75")
    assert ledger.holds() == ()
    assert ledger.audit_log == (
        AuditEntry(1, "reserve", "b", D("4.00"), D("0.00"), balance("10", "4", "0", "6")),
        AuditEntry(2, "reserve", "a", D("5.00"), D("0.00"), balance("10", "9", "0", "1")),
        AuditEntry(3, "settle", "b", D("1.25"), D("2.75"), balance("10", "5", "1.25", "3.75")),
        AuditEntry(4, "settle", "a", D("5.00"), D("0.00"), balance("10", "0", "6.25", "3.75")),
    )


def test_zero_settlement_releases_whole_hold():
    ledger = WorkflowCostLedger(D("5"))
    ledger.reserve("a", D("5"))
    assert ledger.settle("a", D("0")).released == D("5.00")
    assert ledger.snapshot() == balance("5", "0", "0", "5")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("6"))
    before = state(ledger)
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", D("4.01"))
    assert state(ledger) == before
    ledger.reserve("b", D("4"))
    assert ledger.snapshot().available == D("0.00")


def test_settled_charges_still_count_against_cap():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("10"))
    ledger.settle("a", D("7"))
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", D("3.01"))


def test_settlement_above_hold_may_use_available_budget():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("2"))
    ledger.reserve("b", D("3"))
    before = state(ledger)
    with pytest.raises(OverBudgetError):
        ledger.settle("a", D("7.01"))
    assert state(ledger) == before
    entry = ledger.settle("a", D("7"))
    assert entry.released == D("0.00")
    assert entry.balance == balance("10", "3", "7", "0")


def test_duplicate_reservation_is_refused_open_or_settled():
    ledger = WorkflowCostLedger(D("10"))
    ledger.reserve("a", D("1"))
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    before = state(ledger)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", D("1"))
    assert state(ledger) == before


def test_settling_unreserved_or_settled_step_is_refused():
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    ledger.reserve("a", D("1"))
    ledger.settle("a", D("1"))
    before = state(ledger)
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", D("1"))
    assert state(ledger) == before


@pytest.mark.parametrize("amount", [D("-0.001"), D("-1")])
def test_negative_amounts_are_refused(amount):
    with pytest.raises(NegativeAmountError):
        WorkflowCostLedger(amount)
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", amount)
    ledger.reserve("a", D("1"))
    before = state(ledger)
    with pytest.raises(NegativeAmountError):
        ledger.settle("a", amount)
    assert state(ledger) == before


@pytest.mark.parametrize(
    ("amount", "error"),
    [
        (1.5, TypeError),
        (1, TypeError),
        ("1", TypeError),
        (None, TypeError),
        (D("NaN"), ValueError),
        (D("Infinity"), ValueError),
    ],
)
def test_invalid_amounts(amount, error):
    with pytest.raises(error):
        WorkflowCostLedger(amount)
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(error):
        ledger.reserve("a", amount)
    ledger.reserve("a", D("1"))
    with pytest.raises(error):
        ledger.settle("a", amount)


@pytest.mark.parametrize(("step_id", "error"), [("", ValueError), (1, TypeError)])
def test_invalid_step_ids(step_id, error):
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(error):
        ledger.reserve(step_id, D("1"))
    with pytest.raises(error):
        ledger.settle(step_id, D("1"))


def test_errors_share_a_base_class():
    for error in (
        NegativeAmountError,
        OverBudgetError,
        DuplicateReservationError,
        UnreservedStepError,
    ):
        assert issubclass(error, LedgerError)
    assert issubclass(LedgerError, ValueError)


def test_snapshots_are_immutable():
    snapshot = WorkflowCostLedger(D("1")).snapshot()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.cap = D("2")  # type: ignore[misc]
