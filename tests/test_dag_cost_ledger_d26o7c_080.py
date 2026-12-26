from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d26o7c_080 import (
    CostLedger,
    DuplicateStepError,
    InvalidTransitionError,
    LedgerError,
    NegativeAmountError,
    OverBudgetError,
    UnreservedStepError,
)


def make(cap="100.00"):
    return CostLedger("wf-1", cap)


def test_initial_snapshot_is_cap_only():
    ledger = make("10")
    snap = ledger.snapshot()
    assert snap.as_dict() == {
        "cap_usd": "10.00",
        "reserved_usd": "0.00",
        "settled_usd": "0.00",
        "available_usd": "10.00",
    }


def test_reserve_and_settle_full_amount_no_release():
    ledger = make("10")
    ledger.reserve("a", "4.00")
    released = ledger.settle("a", "4.00")
    assert released == Decimal("0.00")
    assert ledger.reserved_usd == Decimal("0.00")
    assert ledger.settled_usd == Decimal("4.00")
    assert ledger.available_usd == Decimal("6.00")
    assert [e.action for e in ledger.audit_log] == ["reserve", "settle"]


def test_partial_refund_on_settlement_releases_remainder():
    ledger = make("10")
    ledger.reserve("a", "5.00")
    released = ledger.settle("a", "3.25")
    assert released == Decimal("1.75")
    assert ledger.released_usd == Decimal("1.75")
    snap = ledger.snapshot()
    assert snap.reserved_usd == Decimal("0.00")
    assert snap.settled_usd == Decimal("3.25")
    assert snap.available_usd == Decimal("6.75")
    assert [(e.action, e.amount_usd) for e in ledger.audit_log] == [
        ("reserve", Decimal("5.00")),
        ("settle", Decimal("3.25")),
        ("release", Decimal("1.75")),
    ]


def test_settle_zero_releases_entire_hold():
    ledger = make("10")
    ledger.reserve("a", "2.00")
    assert ledger.settle("a", 0) == Decimal("2.00")
    assert ledger.available_usd == Decimal("10.00")


def test_exact_cent_rounding_is_half_up():
    ledger = make("1.00")
    assert ledger.reserve("a", "0.005") == Decimal("0.01")
    assert ledger.reserve("b", Decimal("0.004")) == Decimal("0.00")
    assert ledger.reserved_usd == Decimal("0.01")
    released = ledger.settle("a", "0.014")
    assert released == Decimal("0.00")
    assert ledger.settled_usd == Decimal("0.01")


def test_rounding_of_cap_and_int_inputs():
    ledger = CostLedger("wf", 7)
    assert ledger.workflow_cap_usd == Decimal("7.00")
    assert CostLedger("wf", "2.675").workflow_cap_usd == Decimal("2.68")


def test_decimal_arithmetic_has_no_float_drift():
    ledger = make("1.00")
    for i in range(10):
        ledger.reserve(f"s{i}", "0.10")
    assert ledger.reserved_usd == Decimal("1.00")
    assert ledger.available_usd == Decimal("0.00")


def test_holds_are_reported_in_reservation_order():
    ledger = make("10")
    ledger.reserve("b", "1")
    ledger.reserve("a", "2")
    assert list(ledger.holds.items()) == [("b", Decimal("1.00")), ("a", Decimal("2.00"))]
    ledger.holds["x"] = Decimal("9")
    assert "x" not in ledger.holds


def test_audit_sequence_is_ordered_and_snapshot_deterministic():
    ledger = make("10")
    ledger.reserve("a", "1")
    ledger.reserve("b", "2")
    ledger.settle("b", "2")
    ledger.settle("a", "0.50")
    seqs = [e.seq for e in ledger.audit_log]
    assert seqs == list(range(1, len(seqs) + 1))
    assert ledger.snapshot() == ledger.snapshot()
    assert isinstance(ledger.audit_log, tuple)


def test_over_budget_refusal_on_reserve_leaves_ledger_unchanged():
    ledger = make("10")
    ledger.reserve("a", "7.00")
    before = ledger.snapshot()
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    assert ledger.snapshot() == before
    assert "b" not in ledger.holds
    assert len(ledger.audit_log) == 1


def test_reserve_exactly_available_is_allowed():
    ledger = make("10")
    ledger.reserve("a", "10.00")
    assert ledger.available_usd == Decimal("0.00")


def test_over_budget_refusal_when_settled_consumes_cap():
    ledger = make("10")
    ledger.reserve("a", "10")
    ledger.settle("a", "10")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "0.01")


def test_settle_above_hold_is_refused():
    ledger = make("10")
    ledger.reserve("a", "2.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "2.01")
    assert ledger.holds == {"a": Decimal("2.00")}
    assert ledger.settled_usd == Decimal("0.00")


def test_negative_cap_rejected():
    with pytest.raises(NegativeAmountError):
        CostLedger("wf", "-1")


def test_negative_reserve_rejected():
    ledger = make()
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", "-0.01")
    with pytest.raises(NegativeAmountError):
        ledger.reserve("a", Decimal("-1"))
    assert ledger.holds == {}


def test_negative_settlement_rejected():
    ledger = make()
    ledger.reserve("a", "1")
    with pytest.raises(NegativeAmountError):
        ledger.settle("a", "-1")
    assert ledger.holds == {"a": Decimal("1.00")}


def test_negative_amount_error_is_ledger_and_value_error():
    assert issubclass(NegativeAmountError, LedgerError)
    assert issubclass(LedgerError, ValueError)


def test_duplicate_reservation_rejected():
    ledger = make()
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")
    assert ledger.reserved_usd == Decimal("1.00")


def test_reserve_after_settle_is_duplicate():
    ledger = make()
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")


def test_settle_unreserved_step_rejected():
    ledger = make()
    with pytest.raises(UnreservedStepError):
        ledger.settle("ghost", "1")
    assert ledger.audit_log == ()


def test_double_settle_is_invalid_transition():
    ledger = make()
    ledger.reserve("a", "3")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    assert ledger.settled_usd == Decimal("1.00")
    assert ledger.reserved_usd == Decimal("0.00")


@pytest.mark.parametrize("bad", ["abc", "", "NaN", "Infinity"])
def test_invalid_amount_values_rejected(bad):
    ledger = make()
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)


@pytest.mark.parametrize("bad", [None, 1.5, True, [1]])
def test_wrong_amount_types_rejected(bad):
    ledger = make()
    with pytest.raises(TypeError):
        ledger.reserve("a", bad)
    with pytest.raises(TypeError):
        CostLedger("wf", bad)


def test_float_settlement_rejected():
    ledger = make()
    ledger.reserve("a", "1")
    with pytest.raises(TypeError):
        ledger.settle("a", 0.5)


@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_invalid_step_id_rejected(bad):
    ledger = make()
    with pytest.raises(ValueError):
        ledger.reserve(bad, "1")
    with pytest.raises(ValueError):
        ledger.settle(bad, "1")


@pytest.mark.parametrize("bad", ["", "  ", None])
def test_invalid_workflow_id_rejected(bad):
    with pytest.raises(ValueError):
        CostLedger(bad, "1")


def test_huge_amount_rejected_cleanly():
    with pytest.raises(ValueError):
        CostLedger("wf", "1e40")


def test_audit_log_is_immutable_snapshot_copy():
    ledger = make()
    ledger.reserve("a", "1")
    log = ledger.audit_log
    ledger.reserve("b", "1")
    assert len(log) == 1
    assert len(ledger.audit_log) == 2
