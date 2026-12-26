from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d26o8b_029 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    StepState,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap, reserved, settled, released, available) -> BalanceSnapshot:
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        released=Decimal(released),
        available=Decimal(available),
    )


def test_initial_snapshot():
    ledger = WorkflowCostLedger("10")
    assert ledger.snapshot() == snap("10.00", "0.00", "0.00", "0.00", "10.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0.005", "0.01"),
        ("0.004", "0.00"),
        ("1.235", "1.24"),
        ("2.345", "2.35"),
        (Decimal("0.1") + Decimal("0.2"), "0.30"),
        (3, "3.00"),
    ],
)
def test_exact_cent_rounding(raw, expected):
    result = to_cents(raw)
    assert result == Decimal(expected)
    assert str(result) == expected


def test_sub_cent_amounts_sum_exactly():
    ledger = WorkflowCostLedger("1.00")
    for i in range(10):
        ledger.reserve(f"s{i}", "0.10")
    assert ledger.snapshot() == snap("1.00", "1.00", "0.00", "0.00", "0.00")


def test_partial_refund_on_settlement():
    ledger = WorkflowCostLedger("100.00")
    ledger.reserve("fetch", "40.00")
    balance = ledger.settle("fetch", "12.345")
    assert balance == snap("100.00", "0.00", "12.35", "27.65", "87.65")
    assert ledger.step_state("fetch") is StepState.SETTLED


def test_full_charge_and_zero_charge_settlement():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    ledger.settle("a", "4")
    assert ledger.settle("b", "0") == snap("10.00", "0.00", "4.00", "3.00", "6.00")


def test_release_returns_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "2.50")
    assert ledger.release("a") == snap("5.00", "0.00", "0.00", "2.50", "5.00")
    assert ledger.step_state("a") is StepState.RELEASED


def test_over_budget_reservation_refused_without_side_effects():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    before = ledger.snapshot()
    with pytest.raises(LedgerError, match="exceeds available budget"):
        ledger.reserve("b", "4.01")
    assert ledger.snapshot() == before
    assert len(ledger.audit_log) == 1
    ledger.reserve("b", "4.00")
    assert ledger.snapshot().available == Decimal("0.00")


def test_settled_charges_count_against_cap():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "8")
    ledger.settle("a", "7")
    with pytest.raises(LedgerError):
        ledger.reserve("b", "3.01")
    ledger.reserve("b", "3")


def test_settlement_above_hold_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    with pytest.raises(LedgerError, match="exceeds its hold"):
        ledger.settle("a", "2.01")
    assert ledger.step_state("a") is StepState.RESERVED


@pytest.mark.parametrize("bad", ["-0.01", Decimal("-1"), -5])
def test_negative_amounts_rejected(bad):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError, match="negative"):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError, match="negative"):
        ledger.settle("a", bad)
    with pytest.raises(LedgerError, match="negative"):
        WorkflowCostLedger(bad)


@pytest.mark.parametrize("bad", [0.1, True, None, "abc", "NaN", "Infinity"])
def test_non_decimal_or_invalid_amounts_rejected(bad):
    with pytest.raises(LedgerError):
        to_cents(bad)


def test_duplicate_reservation_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", "1")
    ledger.release("a")
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", "1")


def test_invalid_transitions():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError, match="no reservation"):
        ledger.settle("ghost", "1")
    with pytest.raises(LedgerError, match="no reservation"):
        ledger.release("ghost")
    with pytest.raises(LedgerError, match="no reservation"):
        ledger.step_state("ghost")

    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(LedgerError, match="already settled"):
        ledger.settle("a", "1")
    with pytest.raises(LedgerError, match="already settled"):
        ledger.release("a")

    ledger.reserve("b", "2")
    ledger.release("b")
    with pytest.raises(LedgerError, match="already released"):
        ledger.settle("b", "1")
    assert ledger.snapshot() == snap("10.00", "0.00", "1.00", "3.00", "9.00")


def test_audit_log_is_ordered_and_deterministic():
    def run() -> tuple[AuditEntry, ...]:
        ledger = WorkflowCostLedger("20")
        ledger.reserve("plan", "5")
        ledger.reserve("build", "10")
        ledger.settle("plan", "3.333")
        ledger.release("build")
        return ledger.audit_log

    log = run()
    assert log == run()
    assert [(e.seq, e.action, e.step_id, e.amount) for e in log] == [
        (1, "reserve", "plan", Decimal("5.00")),
        (2, "reserve", "build", Decimal("10.00")),
        (3, "settle", "plan", Decimal("3.33")),
        (4, "release", "build", Decimal("10.00")),
    ]
    assert log[1].balance == snap("20.00", "15.00", "0.00", "0.00", "5.00")
    assert log[-1].balance == snap("20.00", "0.00", "3.33", "11.67", "16.67")
