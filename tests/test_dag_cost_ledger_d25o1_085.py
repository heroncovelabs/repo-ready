from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d25o1_085 import (
    RELEASED,
    RESERVED,
    SETTLED,
    BalanceSnapshot,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)


def D(value: str) -> Decimal:
    return Decimal(value)


def test_to_cents_rounds_half_up_exactly():
    assert to_cents("0.005") == D("0.01")
    assert to_cents("0.004") == D("0.00")
    assert to_cents("2.675") == D("2.68")
    assert to_cents(3) == D("3.00")
    assert str(to_cents(D("1.1"))) == "1.10"


@pytest.mark.parametrize("bad", [0.1, True, None, "abc", "NaN", "Infinity", "-0.01", -1])
def test_to_cents_rejects_invalid_amounts(bad):
    with pytest.raises(LedgerError):
        to_cents(bad)


def test_cent_rounding_keeps_totals_exact():
    ledger = WorkflowCostLedger("1.00")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.333")
    assert ledger.snapshot().reserved == D("0.99")
    for step in ("a", "b", "c"):
        ledger.settle(step, "0.3349")
    snap = ledger.snapshot()
    assert snap.settled == D("0.99")
    assert snap.reserved == D("0.00")
    assert snap.available == D("0.01")


def test_partial_refund_on_settlement_releases_remainder():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("fetch", "4.00")
    snap = ledger.settle("fetch", "2.755")
    assert snap == BalanceSnapshot(
        cap=D("10.00"),
        reserved=D("0.00"),
        settled=D("2.76"),
        released=D("1.24"),
        available=D("7.24"),
    )
    entry = ledger.audit_log[-1]
    assert (entry.action, entry.amount, entry.released) == ("settle", D("2.76"), D("1.24"))
    assert ledger.step_status("fetch") == SETTLED


def test_release_returns_full_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "3")
    snap = ledger.release("a")
    assert snap.reserved == D("0.00")
    assert snap.released == D("3.00")
    assert snap.available == D("5.00")
    assert ledger.step_status("a") == RELEASED


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    before = ledger.snapshot()
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "4.01")
    assert ledger.snapshot() == before
    assert ledger.step_status("b") is None
    assert len(ledger.audit_log) == 1
    ledger.reserve("b", "4.00")
    assert ledger.snapshot().available == D("0.00")


def test_settled_charges_still_count_against_cap():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "8.00")
    ledger.settle("a", "7.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    ledger.reserve("b", "3.00")


def test_settle_above_hold_is_refused():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "2.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "2.01")
    assert ledger.step_status("a") == RESERVED


def test_negative_amounts_are_rejected():
    with pytest.raises(LedgerError):
        WorkflowCostLedger("-1")
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "-0.01")
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError):
        ledger.settle("a", "-1")


def test_duplicate_reservation_is_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.reserve("a", "1")


@pytest.mark.parametrize("action", ["settle", "release"])
def test_unreserved_step_transitions_are_rejected(action):
    ledger = WorkflowCostLedger("10")
    args = ("ghost", "1") if action == "settle" else ("ghost",)
    with pytest.raises(InvalidTransitionError):
        getattr(ledger, action)(*args)


def test_finished_steps_cannot_transition_again():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.release("a")
    ledger.reserve("b", "2")
    ledger.release("b")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("b", "1")


def test_audit_log_and_snapshots_are_ordered_and_deterministic():
    def run() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("plan", "5")
        ledger.reserve("build", "10")
        ledger.settle("plan", "4.5")
        ledger.release("build")
        return ledger

    first, second = run(), run()
    assert first.audit_log == second.audit_log
    log = first.audit_log
    assert [e.seq for e in log] == [1, 2, 3, 4]
    assert [(e.action, e.step_id) for e in log] == [
        ("reserve", "plan"),
        ("reserve", "build"),
        ("settle", "plan"),
        ("release", "build"),
    ]
    assert [e.balance.available for e in log] == [D("15.00"), D("5.00"), D("5.50"), D("15.50")]
    assert first.snapshot().as_dict() == {
        "cap": "20.00",
        "reserved": "0.00",
        "settled": "4.50",
        "released": "10.50",
        "available": "15.50",
    }
    assert all(isinstance(v, Decimal) for e in log for v in (e.amount, e.released))
