from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d24a6_159 import (
    InvalidTransitionError,
    OverBudgetError,
    WorkflowCostLedger,
    to_cents,
)


def D(s: str) -> Decimal:
    return Decimal(s)


def make(cap: str = "100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger("wf-1", D(cap))


def test_initial_snapshot():
    ledger = make("50")
    assert ledger.snapshot() == {
        "workflow_id": "wf-1",
        "cap": "50.00",
        "reserved": "0.00",
        "settled": "0.00",
        "released": "0.00",
        "available": "50.00",
    }


def test_reserve_and_settle_full_cost():
    ledger = make()
    assert ledger.reserve("a", D("30.00")) == D("30.00")
    assert ledger.available == D("70.00")
    assert ledger.settle("a", D("30.00")) == D("0.00")
    snap = ledger.snapshot()
    assert snap["reserved"] == "0.00"
    assert snap["settled"] == "30.00"
    assert snap["available"] == "70.00"


def test_partial_refund_on_settlement():
    ledger = make()
    ledger.reserve("a", D("40.00"))
    refund = ledger.settle("a", D("12.50"))
    assert refund == D("27.50")
    assert ledger.settled == D("12.50")
    assert ledger.released == D("27.50")
    assert ledger.available == D("87.50")


def test_release_returns_full_hold():
    ledger = make()
    ledger.reserve("a", D("25"))
    assert ledger.release("a") == D("25.00")
    assert ledger.reserved == D("0.00")
    assert ledger.available == D("100.00")
    assert ledger.released == D("25.00")


def test_exact_cent_rounding_half_up():
    assert to_cents(D("1.005")) == D("1.01")
    assert to_cents(D("1.004")) == D("1.00")
    assert to_cents(D("0.125")) == D("0.13")
    assert to_cents(D("2")) == D("2.00")
    ledger = make("10.005")
    assert ledger.workflow_cap_usd == D("10.01")
    ledger.reserve("a", D("0.335"))
    assert ledger.reserved == D("0.34")
    assert ledger.settle("a", D("0.334")) == D("0.01")
    assert ledger.settled == D("0.33")
    assert ledger.available == D("9.68")


def test_decimal_precision_is_exact():
    ledger = make("0.30")
    ledger.reserve("a", D("0.10"))
    ledger.reserve("b", D("0.20"))
    assert ledger.available == D("0.00")


def test_over_commit_refused():
    ledger = make("100")
    ledger.reserve("a", D("60"))
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", D("40.01"))
    assert ledger.reserved == D("60.00")
    ledger.reserve("b", D("40"))
    assert ledger.available == D("0.00")


def test_settle_over_hold_refused():
    ledger = make()
    ledger.reserve("a", D("10"))
    with pytest.raises(OverBudgetError):
        ledger.settle("a", D("10.01"))
    assert ledger.reserved == D("10.00")
    assert ledger.settled == D("0.00")


def test_refunded_budget_can_be_reused():
    ledger = make("100")
    ledger.reserve("a", D("100"))
    ledger.settle("a", D("20"))
    ledger.reserve("b", D("80"))
    assert ledger.available == D("0.00")


def test_negative_amounts_rejected():
    ledger = make()
    with pytest.raises(ValueError):
        ledger.reserve("a", D("-1"))
    with pytest.raises(ValueError):
        WorkflowCostLedger("wf", D("-0.01"))
    ledger.reserve("a", D("5"))
    with pytest.raises(ValueError):
        ledger.settle("a", D("-0.01"))


def test_zero_amount_allowed():
    ledger = make()
    assert ledger.reserve("a", D("0")) == D("0.00")
    assert ledger.settle("a", D("0")) == D("0.00")


def test_non_decimal_types_rejected():
    ledger = make()
    with pytest.raises(TypeError):
        ledger.reserve("a", 1.5)
    with pytest.raises(TypeError):
        ledger.reserve("a", 1)
    with pytest.raises(TypeError):
        WorkflowCostLedger("wf", 100.0)
    with pytest.raises(TypeError):
        to_cents("1.00")


def test_non_finite_rejected():
    with pytest.raises(ValueError):
        to_cents(D("NaN"))
    with pytest.raises(ValueError):
        to_cents(D("Infinity"))


def test_invalid_identifiers_rejected():
    with pytest.raises(ValueError):
        WorkflowCostLedger("", D("1"))
    ledger = make()
    with pytest.raises(ValueError):
        ledger.reserve("", D("1"))
    with pytest.raises(ValueError):
        ledger.reserve(None, D("1"))  # type: ignore[arg-type]


def test_duplicate_reservation_rejected():
    ledger = make()
    ledger.reserve("a", D("5"))
    with pytest.raises(InvalidTransitionError):
        ledger.reserve("a", D("1"))
    ledger.settle("a", D("5"))
    with pytest.raises(InvalidTransitionError):
        ledger.reserve("a", D("1"))


def test_settle_unreserved_step_rejected():
    ledger = make()
    with pytest.raises(InvalidTransitionError):
        ledger.settle("missing", D("1"))


def test_double_settle_rejected():
    ledger = make()
    ledger.reserve("a", D("5"))
    ledger.settle("a", D("5"))
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", D("1"))


def test_release_unreserved_rejected():
    ledger = make()
    with pytest.raises(InvalidTransitionError):
        ledger.release("missing")
    ledger.reserve("a", D("5"))
    ledger.release("a")
    with pytest.raises(InvalidTransitionError):
        ledger.release("a")


def test_failed_operations_do_not_log():
    ledger = make("10")
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", D("11"))
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", D("1"))
    assert ledger.audit_log == []


def test_audit_log_is_ordered_and_complete():
    ledger = make("100")
    ledger.reserve("a", D("40"))
    ledger.reserve("b", D("30"))
    ledger.settle("a", D("15"))
    ledger.release("b")
    log = ledger.audit_log
    assert [(e.seq, e.action, e.step_id) for e in log] == [
        (1, "reserve", "a"),
        (2, "reserve", "b"),
        (3, "settle", "a"),
        (4, "release", "a"),
        (5, "release", "b"),
    ]
    assert [e.amount for e in log] == [D("40.00"), D("30.00"), D("15.00"), D("25.00"), D("30.00")]
    assert [e.balance_available for e in log] == [
        D("60.00"),
        D("30.00"),
        D("55.00"),
        D("55.00"),
        D("85.00"),
    ]


def test_audit_log_returns_copy():
    ledger = make()
    ledger.reserve("a", D("1"))
    ledger.audit_log.clear()
    assert len(ledger.audit_log) == 1


def test_snapshot_is_deterministic():
    a = make()
    b = make()
    for ledger in (a, b):
        ledger.reserve("x", D("3.333"))
        ledger.settle("x", D("1.111"))
    assert a.snapshot() == b.snapshot()
    assert a.snapshot()["reserved"] == "0.00"
    assert a.snapshot()["settled"] == "1.11"
