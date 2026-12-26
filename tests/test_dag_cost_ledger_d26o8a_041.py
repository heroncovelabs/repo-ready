from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d26o8a_041 import (
    BalanceSnapshot,
    LedgerError,
    WorkflowCostLedger,
    to_cents,
)


def snap(cap, reserved, settled, available):
    return BalanceSnapshot(
        cap=Decimal(cap),
        reserved=Decimal(reserved),
        settled=Decimal(settled),
        available=Decimal(available),
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0.005", "0.01"),
        ("0.004", "0.00"),
        ("1.235", "1.24"),
        ("2.2449", "2.24"),
        (3, "3.00"),
        (Decimal("0.1") + Decimal("0.2"), "0.30"),
    ],
)
def test_to_cents_rounds_half_up_to_exact_cents(raw, expected):
    result = to_cents(raw)
    assert result == Decimal(expected)
    assert str(result) == expected


@pytest.mark.parametrize("raw", [0.1, True, None, "abc", "NaN", "Infinity", "-0.01", -1])
def test_to_cents_rejects_non_decimal_and_negative_input(raw):
    with pytest.raises(LedgerError):
        to_cents(raw)


def test_new_ledger_snapshot():
    ledger = WorkflowCostLedger("10")
    assert ledger.snapshot() == snap("10.00", "0.00", "0.00", "10.00")
    assert ledger.audit_log == ()


def test_reserve_rounds_and_holds_budget():
    ledger = WorkflowCostLedger("1.00")
    ledger.reserve("a", "0.333")
    ledger.reserve("b", "0.335")
    assert ledger.snapshot() == snap("1.00", "0.67", "0.00", "0.33")


def test_settle_partial_refund_releases_remainder():
    ledger = WorkflowCostLedger("5.00")
    ledger.reserve("fetch", "2.50")
    entry = ledger.settle("fetch", "1.755")
    assert entry.amount == Decimal("1.76")
    assert entry.released == Decimal("0.74")
    assert ledger.released_usd == Decimal("0.74")
    assert ledger.snapshot() == snap("5.00", "0.00", "1.76", "3.24")


def test_settle_zero_refunds_whole_hold():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "2")
    ledger.settle("a", "0")
    assert ledger.snapshot() == snap("5.00", "0.00", "0.00", "5.00")
    assert ledger.released_usd == Decimal("2.00")


def test_release_returns_full_hold():
    ledger = WorkflowCostLedger("3")
    ledger.reserve("a", "1.25")
    entry = ledger.release("a")
    assert entry.released == Decimal("1.25")
    assert ledger.snapshot() == snap("3.00", "0.00", "0.00", "3.00")


def test_released_budget_can_be_reserved_again():
    ledger = WorkflowCostLedger("1.00")
    ledger.reserve("a", "1.00")
    ledger.settle("a", "0.40")
    ledger.reserve("b", "0.60")
    assert ledger.snapshot() == snap("1.00", "0.60", "0.40", "0.00")


def test_over_budget_reservation_refused_without_side_effects():
    ledger = WorkflowCostLedger("1.00")
    ledger.reserve("a", "0.60")
    with pytest.raises(LedgerError, match="exceeds available"):
        ledger.reserve("b", "0.41")
    assert ledger.snapshot() == snap("1.00", "0.60", "0.00", "0.40")
    assert len(ledger.audit_log) == 1
    ledger.reserve("b", "0.40")
    assert ledger.snapshot().available == Decimal("0.00")


def test_rounding_up_can_push_reservation_over_budget():
    ledger = WorkflowCostLedger("1.00")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "1.005")


def test_charge_above_hold_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1.00")
    with pytest.raises(LedgerError, match="exceeds its hold"):
        ledger.settle("a", "1.01")
    assert ledger.snapshot() == snap("10.00", "1.00", "0.00", "9.00")


def test_negative_amounts_rejected():
    with pytest.raises(LedgerError):
        WorkflowCostLedger("-1")
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "-0.01")
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError):
        ledger.settle("a", "-0.50")


def test_zero_reservation_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "0.004")


def test_duplicate_reservation_rejected_even_after_settlement():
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


@pytest.mark.parametrize("first", ["settle", "release"])
@pytest.mark.parametrize("second", ["settle", "release"])
def test_closed_step_cannot_transition_again(first, second):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    if first == "settle":
        ledger.settle("a", "1")
    else:
        ledger.release("a")
    before = ledger.snapshot()
    with pytest.raises(LedgerError, match="already"):
        if second == "settle":
            ledger.settle("a", "1")
        else:
            ledger.release("a")
    assert ledger.snapshot() == before


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = WorkflowCostLedger("10.00")
        ledger.reserve("build", "4.00")
        ledger.reserve("test", "3.00")
        ledger.settle("build", "3.25")
        ledger.release("test")
        return ledger

    ledger = run()
    assert [entry.to_dict() for entry in ledger.audit_log] == [
        {
            "seq": 1,
            "action": "reserve",
            "step_id": "build",
            "amount": "4.00",
            "released": "0.00",
            "balance": {"cap": "10.00", "reserved": "4.00", "settled": "0.00", "available": "6.00"},
        },
        {
            "seq": 2,
            "action": "reserve",
            "step_id": "test",
            "amount": "3.00",
            "released": "0.00",
            "balance": {"cap": "10.00", "reserved": "7.00", "settled": "0.00", "available": "3.00"},
        },
        {
            "seq": 3,
            "action": "settle",
            "step_id": "build",
            "amount": "3.25",
            "released": "0.75",
            "balance": {"cap": "10.00", "reserved": "3.00", "settled": "3.25", "available": "3.75"},
        },
        {
            "seq": 4,
            "action": "release",
            "step_id": "test",
            "amount": "3.00",
            "released": "3.00",
            "balance": {"cap": "10.00", "reserved": "0.00", "settled": "3.25", "available": "6.75"},
        },
    ]
    assert run().audit_log == ledger.audit_log


def test_balances_are_decimal_and_reconcile_to_cap():
    ledger = WorkflowCostLedger("7.77")
    ledger.reserve("a", "1.111")
    ledger.reserve("b", "2.225")
    ledger.settle("a", "0.999")
    for entry in ledger.audit_log:
        balance = entry.balance
        assert all(
            isinstance(value, Decimal)
            for value in (balance.cap, balance.reserved, balance.settled, balance.available)
        )
        assert balance.reserved + balance.settled + balance.available == balance.cap
