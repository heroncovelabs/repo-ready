from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_m23_c11 import (
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.005", Decimal("1.01")),
        ("1.004", Decimal("1.00")),
        ("0.125", Decimal("0.13")),
        (3, Decimal("3.00")),
        (Decimal("2.5"), Decimal("2.50")),
    ],
)
def test_to_cents_rounds_half_up_to_exact_cents(raw, expected):
    value = to_cents(raw)
    assert value == expected
    assert value.as_tuple().exponent == -2


@pytest.mark.parametrize("raw", [0.1, True, "abc", "NaN", "Infinity", None])
def test_to_cents_rejects_non_decimal_or_non_finite(raw):
    with pytest.raises(LedgerError):
        to_cents(raw)


def test_rounded_amounts_sum_exactly():
    ledger = WorkflowCostLedger("1.00")
    for i in range(3):
        ledger.reserve(f"s{i}", "0.333")
    snap = ledger.snapshot()
    assert snap.reserved == Decimal("0.99")
    assert snap.available == Decimal("0.01")


def test_settlement_releases_partial_refund():
    ledger = WorkflowCostLedger("100")
    ledger.reserve("fetch", "40.00")
    snap = ledger.settle("fetch", "25.555")
    assert snap == BalanceSnapshot(
        cap=Decimal("100.00"),
        reserved=Decimal("0.00"),
        settled=Decimal("25.56"),
        released=Decimal("14.44"),
        available=Decimal("74.44"),
    )
    assert ledger.step_state("fetch") is StepState.SETTLED


def test_release_returns_full_hold():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "7")
    snap = ledger.release("a")
    assert snap.reserved == Decimal("0.00")
    assert snap.released == Decimal("7.00")
    assert snap.available == Decimal("10.00")
    assert ledger.step_state("a") is StepState.RELEASED


def test_reserve_up_to_cap_then_refuse_over_budget():
    ledger = WorkflowCostLedger("50.00")
    ledger.reserve("a", "30.00")
    ledger.reserve("b", "20.00")
    assert ledger.snapshot().available == Decimal("0.00")
    with pytest.raises(LedgerError, match="exceeds available budget"):
        ledger.reserve("c", "0.01")
    assert len(ledger.audit_log) == 2


def test_released_remainder_can_be_reserved_again():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "10")
    ledger.settle("a", "6")
    with pytest.raises(LedgerError):
        ledger.reserve("b", "4.01")
    ledger.reserve("b", "4")
    assert ledger.snapshot().available == Decimal("0.00")


def test_settlement_above_hold_is_refused():
    ledger = WorkflowCostLedger("100")
    ledger.reserve("a", "10")
    with pytest.raises(LedgerError, match="exceeds its hold"):
        ledger.settle("a", "10.01")
    assert ledger.step_state("a") is StepState.RESERVED


def test_negative_amounts_rejected():
    with pytest.raises(LedgerError, match="negative"):
        WorkflowCostLedger("-1")
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError, match="negative"):
        ledger.reserve("a", "-0.01")
    ledger.reserve("a", "5")
    with pytest.raises(LedgerError, match="negative"):
        ledger.settle("a", "-1")


def test_duplicate_reservation_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", "1")


def test_settle_or_release_unreserved_step_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError, match="unreserved"):
        ledger.settle("ghost", "1")
    with pytest.raises(LedgerError, match="unreserved"):
        ledger.release("ghost")
    with pytest.raises(LedgerError, match="unknown step"):
        ledger.step_state("ghost")


@pytest.mark.parametrize(
    ("first", "second"),
    [("settle", "settle"), ("settle", "release"), ("release", "settle"), ("release", "release")],
)
def test_invalid_transitions_after_terminal_state(first, second):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "5")
    getattr(ledger, first)("a", *(["2"] if first == "settle" else []))
    before = ledger.snapshot()
    with pytest.raises(LedgerError, match="in state"):
        getattr(ledger, second)("a", *(["1"] if second == "settle" else []))
    assert ledger.snapshot() == before
    assert len(ledger.audit_log) == 2


def test_audit_log_is_ordered_and_deterministic():
    def run() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("plan", "5")
        ledger.reserve("build", "8")
        ledger.settle("plan", "3.25")
        ledger.release("build")
        return ledger

    first, second = run(), run()
    assert first.audit_log == second.audit_log
    log = first.audit_log
    assert [e.seq for e in log] == [1, 2, 3, 4]
    assert [(e.action, e.step_id, e.amount) for e in log] == [
        ("reserve", "plan", Decimal("5.00")),
        ("reserve", "build", Decimal("8.00")),
        ("settle", "plan", Decimal("3.25")),
        ("release", "build", Decimal("8.00")),
    ]
    assert log[1].snapshot.available == Decimal("7.00")
    assert log[-1].snapshot.to_dict() == {
        "cap": "20.00",
        "reserved": "0.00",
        "settled": "3.25",
        "released": "9.75",
        "available": "16.75",
    }
