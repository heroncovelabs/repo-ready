from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d25o4_129 import LedgerError, WorkflowCostLedger


def D(s: str) -> Decimal:
    return Decimal(s)


def assert_balanced(ledger: WorkflowCostLedger) -> None:
    rec = ledger.reconcile()
    assert rec.difference_usd == D("0.00"), rec
    assert rec.balanced


def test_snapshot_tracks_cap_reserved_settled_available():
    ledger = WorkflowCostLedger(D("100.00"))
    ledger.reserve("a", D("30.00"))
    snap = ledger.snapshot()
    assert (snap.cap_usd, snap.reserved_usd, snap.settled_usd, snap.available_usd) == (
        D("100.00"), D("30.00"), D("0.00"), D("70.00"))
    ledger.settle("a", D("20.00"))
    snap = ledger.snapshot()
    assert (snap.reserved_usd, snap.settled_usd, snap.available_usd) == (
        D("0.00"), D("20.00"), D("80.00"))


def test_decimal_only_arithmetic_rejects_floats():
    with pytest.raises(LedgerError):
        WorkflowCostLedger(10.0)
    ledger = WorkflowCostLedger(D("10"))
    with pytest.raises(LedgerError):
        ledger.reserve("a", 1.5)
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("NaN"))


def test_cent_rounding_half_up_on_reserve():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("1.005"))
    assert ledger.snapshot().reserved_usd == D("1.01")


def test_cent_rounding_half_up_on_settle():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("2.00"))
    ledger.settle("a", D("1.004"))
    assert ledger.snapshot().settled_usd == D("1.00")
    assert ledger.audit_log[-1].amount_usd == D("1.00")
    assert_balanced(ledger)


def test_cent_rounding_cap_and_int_input():
    assert WorkflowCostLedger(D("0.005")).snapshot().cap_usd == D("0.01")
    ledger = WorkflowCostLedger(5)
    assert ledger.snapshot().cap_usd == D("5.00")


def test_negative_reserve_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("-1.00"))
    assert ledger.audit_log == ()


def test_negative_settle_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("5.00"))
    with pytest.raises(LedgerError):
        ledger.settle("a", D("-0.01"))
    assert_balanced(ledger)
    assert ledger.snapshot().settled_usd == D("0.00")


def test_negative_cap_refused():
    with pytest.raises(LedgerError):
        WorkflowCostLedger(D("-1.00"))


def test_duplicate_step_reservation_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("1.00"))
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("1.00"))
    assert ledger.snapshot().reserved_usd == D("1.00")


def test_duplicate_reservation_refused_after_settlement():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("1.00"))
    ledger.settle("a", D("1.00"))
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("1.00"))


def test_settle_unreserved_step_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    with pytest.raises(LedgerError):
        ledger.settle("ghost", D("1.00"))
    assert ledger.audit_log == ()


def test_release_unreserved_step_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    with pytest.raises(LedgerError):
        ledger.release("ghost")


def test_settle_twice_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("3.00"))
    with pytest.raises(LedgerError):
        ledger.settle("a", D("1.00"))
    assert ledger.snapshot().settled_usd == D("3.00")
    assert_balanced(ledger)


def test_release_after_settle_refused_and_settle_after_release_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("4.00"))
    with pytest.raises(LedgerError):
        ledger.release("a")
    ledger.reserve("b", D("2.00"))
    ledger.release("b")
    with pytest.raises(LedgerError):
        ledger.settle("b", D("1.00"))
    assert_balanced(ledger)


def test_empty_step_id_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    with pytest.raises(LedgerError):
        ledger.reserve("", D("1.00"))


def test_over_commit_reservation_refused():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("6.00"))
    with pytest.raises(LedgerError):
        ledger.reserve("b", D("4.01"))
    ledger.reserve("b", D("4.00"))  # exactly the remaining budget is fine
    assert ledger.snapshot().available_usd == D("0.00")
    assert_balanced(ledger)


def test_over_commit_counts_settled_spend():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("5.00"))
    ledger.settle("a", D("5.00"))
    with pytest.raises(LedgerError):
        ledger.reserve("b", D("5.01"))


def test_charge_exactly_at_hold_has_no_refund_or_excess():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("3.33"))
    ledger.settle("a", D("3.33"))
    rec = ledger.reconcile()
    assert rec.released_usd == D("0.00")
    assert rec.excess_usd == D("0.00")
    assert rec.settled_usd == D("3.33")
    assert rec.on_hold_usd == D("0.00")
    assert_balanced(ledger)


def test_partial_refund_on_settlement_releases_remainder():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("5.00"))
    ledger.settle("a", D("3.20"))
    snap = ledger.snapshot()
    assert snap.settled_usd == D("3.20")
    assert snap.reserved_usd == D("0.00")
    assert snap.available_usd == D("6.80")
    rec = ledger.reconcile()
    assert rec.released_usd == D("1.80")
    assert rec.excess_usd == D("0.00")
    assert_balanced(ledger)


def test_partial_refund_rounds_exact_cents():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("1.00"))
    ledger.settle("a", D("0.335"))  # rounds to 0.34, refund 0.66
    assert ledger.snapshot().settled_usd == D("0.34")
    assert ledger.reconcile().released_usd == D("0.66")
    assert_balanced(ledger)


def test_charge_above_hold_accepted_when_free_budget_covers_excess():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("6.00"))  # excess 2.00, free budget 6.00
    snap = ledger.snapshot()
    assert snap.settled_usd == D("6.00")
    assert snap.available_usd == D("4.00")
    rec = ledger.reconcile()
    assert rec.excess_usd == D("2.00")
    assert rec.released_usd == D("0.00")
    assert_balanced(ledger)


def test_charge_above_hold_accepted_exactly_to_cap():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("10.00"))
    assert ledger.snapshot().available_usd == D("0.00")
    assert_balanced(ledger)


def test_over_budget_charge_refused_and_state_unchanged():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.reserve("b", D("4.00"))
    # free budget for a's excess: 10 - 4 (b's hold) = 6, so a may charge up to 6.
    with pytest.raises(LedgerError):
        ledger.settle("a", D("6.01"))
    snap = ledger.snapshot()
    assert snap.settled_usd == D("0.00")
    assert snap.reserved_usd == D("8.00")
    assert len(ledger.audit_log) == 2
    assert_balanced(ledger)
    ledger.settle("a", D("6.00"))  # exactly the free budget
    assert_balanced(ledger)


def test_over_budget_refusal_after_other_settlement():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("2.00"))
    ledger.reserve("b", D("2.00"))
    ledger.settle("b", D("7.00"))  # excess 5, free 6 -> accepted
    # a's hold is 2.00 and free budget is 10 - 7 = 3.00, so a may charge up to 3.00.
    with pytest.raises(LedgerError):
        ledger.settle("a", D("3.01"))
    assert ledger.snapshot().settled_usd == D("7.00")
    ledger.settle("a", D("3.00"))
    assert ledger.snapshot().available_usd == D("0.00")
    assert_balanced(ledger)


def test_release_open_hold_returns_full_amount():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.release("a")
    assert ledger.snapshot().available_usd == D("10.00")
    rec = ledger.reconcile()
    assert rec.released_usd == D("4.00")
    assert rec.on_hold_usd == D("0.00")
    assert_balanced(ledger)


def test_reconcile_after_every_step_kind():
    ledger = WorkflowCostLedger(D("20.00"))
    assert_balanced(ledger)
    ledger.reserve("below", D("5.00"))
    assert_balanced(ledger)
    ledger.reserve("exact", D("3.00"))
    assert_balanced(ledger)
    ledger.reserve("above", D("2.00"))
    assert_balanced(ledger)
    ledger.reserve("released", D("1.00"))
    assert_balanced(ledger)
    ledger.reserve("open", D("4.00"))
    assert_balanced(ledger)
    ledger.settle("below", D("1.25"))
    assert_balanced(ledger)
    ledger.settle("exact", D("3.00"))
    assert_balanced(ledger)
    ledger.settle("above", D("3.50"))  # excess 1.50, free covers it
    assert_balanced(ledger)
    ledger.release("released")
    assert_balanced(ledger)
    rec = ledger.reconcile()
    assert rec.holds_usd == D("15.00")
    assert rec.excess_usd == D("1.50")
    assert rec.settled_usd == D("7.75")
    assert rec.released_usd == D("4.75")  # 3.75 + 0 + 0 + 1.00
    assert rec.on_hold_usd == D("4.00")
    assert rec.balanced


def test_audit_log_is_ordered_and_deterministic():
    def build() -> WorkflowCostLedger:
        ledger = WorkflowCostLedger(D("10.00"))
        ledger.reserve("a", D("3.00"))
        ledger.reserve("b", D("2.00"))
        ledger.settle("a", D("4.00"))
        ledger.release("b")
        return ledger

    first = build().audit_log
    second = build().audit_log
    assert first == second
    assert [e.seq for e in first] == [1, 2, 3, 4]
    assert [(e.event, e.step_id) for e in first] == [
        ("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release", "b")]
    assert first[2].excess_usd == D("1.00")
    assert first[-1].available_after_usd == D("6.00")


def test_refused_operations_leave_no_audit_entry():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("1.00"))
    before = ledger.audit_log
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("1.00"))
    with pytest.raises(LedgerError):
        ledger.settle("nope", D("1.00"))
    assert ledger.audit_log == before


def test_snapshot_is_stable_across_calls():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("2.50"))
    assert ledger.snapshot() == ledger.snapshot()
