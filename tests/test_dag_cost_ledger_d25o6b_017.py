from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d25o6b_017 import (
    BalanceSnapshot,
    DagCostLedger,
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    LedgerError,
    OverBudgetError,
)


def make(cap="100.00"):
    return DagCostLedger("wf-1", cap)


def test_initial_snapshot_and_properties():
    ledger = make("10")
    assert ledger.workflow_id == "wf-1"
    assert ledger.workflow_cap_usd == Decimal("10.00")
    assert ledger.snapshot() == BalanceSnapshot(
        cap=Decimal("10.00"),
        reserved=Decimal("0.00"),
        settled=Decimal("0.00"),
        available=Decimal("10.00"),
    )
    assert ledger.released_total == Decimal("0.00")
    assert ledger.audit_log == ()


def test_reserve_then_settle_full_cost():
    ledger = make("10.00")
    assert ledger.reserve("a", "4.00") == Decimal("4.00")
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        Decimal("4.00"), Decimal("0.00"), Decimal("6.00"))
    assert ledger.settle("a", "4.00") == Decimal("0.00")
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        Decimal("0.00"), Decimal("4.00"), Decimal("6.00"))
    assert ledger.step("a").state == "settled"


def test_partial_refund_on_settlement_releases_remainder():
    ledger = make("10.00")
    ledger.reserve("a", "5.00")
    assert ledger.settle("a", "3.25") == Decimal("1.75")
    snap = ledger.snapshot()
    assert snap.reserved == Decimal("0.00")
    assert snap.settled == Decimal("3.25")
    assert snap.available == Decimal("6.75")
    assert ledger.released_total == Decimal("1.75")
    assert ledger.step("a").actual == Decimal("3.25")


def test_settle_zero_refunds_whole_hold():
    ledger = make("10.00")
    ledger.reserve("a", "2.00")
    assert ledger.settle("a", 0) == Decimal("2.00")
    assert ledger.snapshot().available == Decimal("10.00")


def test_exact_cent_rounding_half_up():
    ledger = make("1.005")
    assert ledger.workflow_cap_usd == Decimal("1.01")
    assert ledger.reserve("a", "0.005") == Decimal("0.01")
    assert ledger.reserve("b", Decimal("0.014")) == Decimal("0.01")
    assert ledger.settle("a", "0.004") == Decimal("0.01")
    snap = ledger.snapshot()
    assert snap.settled == Decimal("0.00")
    assert snap.reserved == Decimal("0.01")
    assert snap.available == Decimal("1.00")


def test_settle_rounds_actual_to_cents():
    ledger = make("10.00")
    ledger.reserve("a", "3.00")
    assert ledger.settle("a", "2.005") == Decimal("0.99")
    assert ledger.snapshot().settled == Decimal("2.01")


def test_int_amounts_accepted_and_decimal_exact():
    ledger = make(5)
    ledger.reserve("a", 1)
    assert ledger.snapshot().reserved == Decimal("1.00")
    assert ledger.snapshot().cap == Decimal("5.00")


def test_over_budget_refused_and_state_unchanged():
    ledger = make("10.00")
    ledger.reserve("a", "7.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    assert ledger.snapshot().available == Decimal("3.00")
    assert ledger.reserve("b", "3.00") == Decimal("3.00")
    assert ledger.snapshot().available == Decimal("0.00")


def test_over_budget_counts_settled_spend():
    ledger = make("10.00")
    ledger.reserve("a", "10.00")
    ledger.settle("a", "9.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "1.01")
    assert ledger.reserve("b", "1.00") == Decimal("1.00")


def test_settle_actual_above_hold_refused():
    ledger = make("10.00")
    ledger.reserve("a", "2.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "2.01")
    assert ledger.step("a").state == "reserved"
    assert ledger.snapshot().reserved == Decimal("2.00")


@pytest.mark.parametrize("bad", [-1, "-0.01", Decimal("-0.01")])
def test_negative_reserve_rejected(bad):
    ledger = make("10.00")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", bad)
    assert ledger.audit_log == ()


def test_negative_settle_rejected():
    ledger = make("10.00")
    ledger.reserve("a", "2.00")
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", "-1.00")
    assert ledger.step("a").state == "reserved"


@pytest.mark.parametrize("bad", [1.5, True, None, [1], "abc", "1,00", Decimal("NaN"), Decimal("Infinity"), "sNaN"])
def test_non_decimal_or_non_finite_amounts_rejected(bad):
    ledger = make("10.00")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", bad)


def test_negative_or_invalid_cap_rejected():
    with pytest.raises(InvalidAmountError):
        DagCostLedger("wf", "-1.00")
    with pytest.raises(InvalidAmountError):
        DagCostLedger("wf", 1.0)
    with pytest.raises(InvalidAmountError):
        DagCostLedger("wf", Decimal("Infinity"))


def test_invalid_workflow_and_step_ids_rejected():
    with pytest.raises(InvalidAmountError):
        DagCostLedger("", "1.00")
    ledger = make()
    with pytest.raises(InvalidAmountError):
        ledger.reserve("", "1.00")
    with pytest.raises(InvalidAmountError):
        ledger.reserve(None, "1.00")


def test_duplicate_reservation_rejected_even_after_settle():
    ledger = make("10.00")
    ledger.reserve("a", "1.00")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1.00")
    ledger.settle("a", "1.00")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1.00")
    assert ledger.snapshot().reserved == Decimal("0.00")


def test_settle_unreserved_step_rejected():
    ledger = make("10.00")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("ghost", "1.00")


def test_settle_twice_rejected():
    ledger = make("10.00")
    ledger.reserve("a", "1.00")
    ledger.settle("a", "1.00")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "0.00")
    assert ledger.snapshot().settled == Decimal("1.00")


def test_release_then_settle_rejected():
    ledger = make("10.00")
    ledger.reserve("a", "1.00")
    ledger.release("a")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "0.50")
    with pytest.raises(InvalidTransitionError):
        ledger.release("a")


def test_release_unknown_step_rejected():
    with pytest.raises(InvalidTransitionError):
        make().release("nope")


def test_step_lookup_unknown_rejected():
    with pytest.raises(InvalidTransitionError):
        make().step("nope")


def test_release_returns_hold_without_charge():
    ledger = make("10.00")
    ledger.reserve("a", "4.00")
    assert ledger.release("a") == Decimal("4.00")
    snap = ledger.snapshot()
    assert snap.reserved == Decimal("0.00")
    assert snap.settled == Decimal("0.00")
    assert snap.available == Decimal("10.00")
    assert ledger.released_total == Decimal("4.00")


def test_multi_step_totals_and_released_total():
    ledger = make("20.00")
    ledger.reserve("a", "5.00")
    ledger.reserve("b", "5.00")
    ledger.reserve("c", "5.00")
    ledger.settle("a", "4.10")
    ledger.release("b")
    ledger.settle("c", "5.00")
    snap = ledger.snapshot()
    assert snap == BalanceSnapshot(
        cap=Decimal("20.00"),
        reserved=Decimal("0.00"),
        settled=Decimal("9.10"),
        available=Decimal("10.90"),
    )
    assert ledger.released_total == Decimal("5.90")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = make("10.00")
        ledger.reserve("a", "5.00")
        ledger.reserve("b", "2.00")
        ledger.settle("a", "3.00")
        ledger.release("b")
        return ledger.audit_log

    log = run()
    assert [e.seq for e in log] == [1, 2, 3, 4, 5]
    assert [(e.action, e.step_id, e.amount) for e in log] == [
        ("reserve", "a", Decimal("5.00")),
        ("reserve", "b", Decimal("2.00")),
        ("settle", "a", Decimal("3.00")),
        ("release", "a", Decimal("2.00")),
        ("release", "b", Decimal("2.00")),
    ]
    assert run() == log


def test_failed_operations_leave_no_audit_entries():
    ledger = make("1.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", "2.00")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "0.00")
    assert ledger.audit_log == ()


def test_snapshot_is_independent_of_later_changes():
    ledger = make("10.00")
    before = ledger.snapshot()
    ledger.reserve("a", "1.00")
    assert before.reserved == Decimal("0.00")


def test_errors_share_base_class():
    for exc in (InvalidAmountError, OverBudgetError, DuplicateStepError, InvalidTransitionError):
        assert issubclass(exc, LedgerError)
