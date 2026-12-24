from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_m23_a11 import (
    AuditEntry,
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
)


def D(value: str) -> Decimal:
    return Decimal(value)


def test_new_ledger_has_full_cap_available():
    ledger = WorkflowCostLedger("10")
    assert ledger.snapshot() == BalanceSnapshot(
        cap=D("10.00"),
        reserved=D("0.00"),
        settled=D("0.00"),
        released=D("0.00"),
        available=D("10.00"),
    )
    assert ledger.audit_log == ()


def test_amounts_round_half_up_to_exact_cents():
    ledger = WorkflowCostLedger("1.005")
    assert ledger.snapshot().cap == D("1.01")
    snapshot = ledger.reserve("a", "0.333")
    assert snapshot.reserved == D("0.33")
    snapshot = ledger.settle("a", D("0.125"))
    assert snapshot.settled == D("0.13")
    assert snapshot.released == D("0.20")
    assert snapshot.available == D("0.88")
    assert all(isinstance(value, Decimal) for value in vars(snapshot).values())


def test_cent_sums_do_not_drift():
    ledger = WorkflowCostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
        ledger.settle(step, "0.10")
    snapshot = ledger.snapshot()
    assert snapshot.settled == D("0.30")
    assert snapshot.available == D("0.00")


def test_settlement_releases_partial_refund():
    ledger = WorkflowCostLedger("5.00")
    ledger.reserve("extract", "2.50")
    snapshot = ledger.settle("extract", "1.75")
    assert snapshot == BalanceSnapshot(
        cap=D("5.00"),
        reserved=D("0.00"),
        settled=D("1.75"),
        released=D("0.75"),
        available=D("3.25"),
    )
    assert ledger.audit_log[-1].released == D("0.75")


def test_settlement_at_full_hold_releases_nothing():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "2")
    snapshot = ledger.settle("a", "2")
    assert snapshot.released == D("0.00")
    assert snapshot.settled == D("2.00")


def test_release_returns_full_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "3")
    snapshot = ledger.release("a")
    assert snapshot.reserved == D("0.00")
    assert snapshot.released == D("3.00")
    assert snapshot.available == D("5.00")


def test_over_budget_reservation_is_refused_without_side_effects():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6")
    before = ledger.snapshot()
    with pytest.raises(LedgerError, match="exceeds available budget"):
        ledger.reserve("b", "4.01")
    assert ledger.snapshot() == before
    assert len(ledger.audit_log) == 1
    ledger.reserve("b", "4")
    assert ledger.snapshot().available == D("0.00")


def test_settled_charges_count_against_cap():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "8")
    ledger.settle("a", "7")
    with pytest.raises(LedgerError):
        ledger.reserve("b", "3.01")
    ledger.reserve("b", "3")


def test_settlement_above_hold_is_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    with pytest.raises(LedgerError, match="exceeds its hold"):
        ledger.settle("a", "2.01")
    assert ledger.snapshot().reserved == D("2.00")


@pytest.mark.parametrize("amount", ["-0.01", D("-1"), -5, "NaN", "Infinity", "abc"])
def test_invalid_amounts_are_rejected(amount):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", amount)
    ledger.reserve("b", "1")
    with pytest.raises(LedgerError):
        ledger.settle("b", amount)
    with pytest.raises(LedgerError):
        WorkflowCostLedger(amount)


@pytest.mark.parametrize("amount", [1.5, True, None])
def test_non_decimal_types_are_rejected(amount):
    with pytest.raises(TypeError):
        WorkflowCostLedger(amount)
    with pytest.raises(TypeError):
        WorkflowCostLedger("10").reserve("a", amount)


def test_duplicate_reservation_is_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", "1")


def test_settling_unreserved_step_is_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError, match="no reservation"):
        ledger.settle("ghost", "1")
    with pytest.raises(LedgerError, match="no reservation"):
        ledger.release("ghost")


@pytest.mark.parametrize(
    "close, then",
    [
        (lambda led: led.settle("a", "1"), lambda led: led.settle("a", "1")),
        (lambda led: led.settle("a", "1"), lambda led: led.release("a")),
        (lambda led: led.release("a"), lambda led: led.settle("a", "1")),
        (lambda led: led.release("a"), lambda led: led.release("a")),
    ],
)
def test_closed_step_cannot_transition_again(close, then):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    close(ledger)
    before = ledger.snapshot()
    with pytest.raises(LedgerError, match="already closed"):
        then(ledger)
    assert ledger.snapshot() == before


def test_audit_log_is_ordered_and_deterministic():
    def run() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("fetch", "3")
        ledger.reserve("train", "5")
        ledger.settle("fetch", "2.40")
        ledger.release("train")
        return ledger

    ledger = run()
    log = ledger.audit_log
    assert [(e.sequence, e.action, e.step_id) for e in log] == [
        (1, "reserve", "fetch"),
        (2, "reserve", "train"),
        (3, "settle", "fetch"),
        (4, "release", "train"),
    ]
    assert log[2] == AuditEntry(
        sequence=3,
        action="settle",
        step_id="fetch",
        amount=D("2.40"),
        released=D("0.60"),
        balance=BalanceSnapshot(
            cap=D("10.00"),
            reserved=D("5.00"),
            settled=D("2.40"),
            released=D("0.60"),
            available=D("2.60"),
        ),
    )
    assert log[-1].balance == ledger.snapshot()
    assert run().audit_log == log


def test_snapshot_as_dict_has_fixed_key_order():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1.5")
    assert list(ledger.snapshot().as_dict().items()) == [
        ("cap", "10.00"),
        ("reserved", "1.50"),
        ("settled", "0.00"),
        ("released", "0.00"),
        ("available", "8.50"),
    ]


def test_audit_log_is_read_only_copy():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    log = ledger.audit_log
    ledger.release("a")
    assert len(log) == 1
    assert len(ledger.audit_log) == 2
