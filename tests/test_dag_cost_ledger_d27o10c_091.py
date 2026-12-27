from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d27o10c_091 import LedgerError, WorkflowCostLedger


def D(value: str) -> Decimal:
    return Decimal(value)


def assert_balanced(ledger: WorkflowCostLedger) -> None:
    rec = ledger.reconcile()
    assert rec.ok, rec


# ----------------------------------------------------------------- C1 / C3


def test_snapshot_starts_at_cap_with_nothing_reserved():
    ledger = WorkflowCostLedger("100.00")
    snap = ledger.snapshot()
    assert snap.as_dict() == {
        "cap": "100.00",
        "reserved": "0.00",
        "settled": "0.00",
        "available": "100.00",
    }
    assert_balanced(ledger)


def test_reserve_then_settle_below_hold_releases_remainder():
    ledger = WorkflowCostLedger("100.00")
    ledger.reserve("a", "10.00")
    assert ledger.snapshot().reserved == D("10.00")
    assert_balanced(ledger)

    snap = ledger.settle("a", "7.25")
    assert snap.reserved == D("0.00")
    assert snap.settled == D("7.25")
    assert snap.available == D("92.75")
    assert ledger.reconcile().released == D("2.75")
    assert_balanced(ledger)


def test_settle_exactly_at_hold_releases_nothing():
    ledger = WorkflowCostLedger("50")
    ledger.reserve("a", "20")
    snap = ledger.settle("a", "20")
    assert snap.settled == D("20.00")
    assert snap.available == D("30.00")
    assert ledger.reconcile().released == D("0.00")
    assert ledger.reconcile().excess == D("0.00")
    assert_balanced(ledger)


def test_settle_above_hold_accepted_when_free_budget_covers_excess():
    ledger = WorkflowCostLedger("100.00")
    ledger.reserve("a", "10.00")
    ledger.reserve("b", "10.00")
    # free for a's excess: 100 - 10(a) - 10(b) - 0 = 80
    snap = ledger.settle("a", "15.00")
    assert snap.settled == D("15.00")
    assert snap.reserved == D("10.00")
    assert snap.available == D("75.00")
    rec = ledger.reconcile()
    assert rec.excess == D("5.00")
    assert rec.released == D("0.00")
    assert_balanced(ledger)


def test_settle_above_hold_refused_when_free_budget_short():
    ledger = WorkflowCostLedger("20.00")
    ledger.reserve("a", "10.00")
    ledger.reserve("b", "9.00")
    # free for a's excess = 20 - 10(a) - 9(b) = 1.00; excess 1.01 refused
    with pytest.raises(LedgerError):
        ledger.settle("a", "11.01")
    assert ledger.state_of("a") == "reserved"
    assert ledger.snapshot().available == D("1.00")
    assert_balanced(ledger)

    ledger.settle("a", "11.00")
    assert ledger.snapshot().available == D("0.00")
    assert ledger.snapshot().reserved + ledger.snapshot().settled == D("20.00")
    assert_balanced(ledger)


def test_reconcile_after_every_kind_of_step():
    ledger = WorkflowCostLedger("100.00")
    ledger.reserve("below", "10.00")
    assert_balanced(ledger)
    ledger.reserve("exact", "10.00")
    assert_balanced(ledger)
    ledger.reserve("above", "10.00")
    assert_balanced(ledger)
    ledger.reserve("released", "10.00")
    assert_balanced(ledger)
    ledger.reserve("open", "10.00")
    assert_balanced(ledger)

    ledger.settle("below", "4.00")
    assert_balanced(ledger)
    ledger.settle("exact", "10.00")
    assert_balanced(ledger)
    ledger.settle("above", "13.00")
    assert_balanced(ledger)
    ledger.release("released")
    assert_balanced(ledger)

    rec = ledger.reconcile()
    assert rec.holds == D("50.00")
    assert rec.excess == D("3.00")
    assert rec.settled == D("27.00")
    assert rec.released == D("16.00")
    assert rec.still_on_hold == D("10.00")
    assert rec.holds + rec.excess == rec.settled + rec.released + rec.still_on_hold


def test_release_returns_full_hold():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6")
    snap = ledger.release("a")
    assert snap.reserved == D("0.00")
    assert snap.available == D("10.00")
    assert ledger.reconcile().released == D("6.00")
    assert_balanced(ledger)


def test_snapshot_is_deterministic_and_audit_is_ordered():
    def run():
        ledger = WorkflowCostLedger("100")
        ledger.reserve("a", "10")
        ledger.reserve("b", "20")
        ledger.settle("a", "8")
        ledger.release("b")
        return ledger

    first, second = run(), run()
    assert first.snapshot() == second.snapshot()
    assert first.audit_log == second.audit_log
    assert [e.seq for e in first.audit_log] == [1, 2, 3, 4]
    assert [(e.action, e.step_id) for e in first.audit_log] == [
        ("reserve", "a"),
        ("reserve", "b"),
        ("settle", "a"),
        ("release", "b"),
    ]
    last = first.audit_log[-1]
    assert last.reserved_after == D("0.00")
    assert last.settled_after == D("8.00")
    assert last.available_after == D("92.00")


def test_audit_entries_are_not_mutated_by_later_steps():
    ledger = WorkflowCostLedger("100")
    ledger.reserve("a", "10")
    before = ledger.audit_log
    ledger.settle("a", "5")
    assert len(before) == 1
    assert len(ledger.audit_log) == 2
    assert before[0].reserved_after == D("10.00")


# ------------------------------------------------------------------ C2


def test_reserve_over_cap_refused():
    ledger = WorkflowCostLedger("100.00")
    ledger.reserve("a", "60.00")
    with pytest.raises(LedgerError):
        ledger.reserve("b", "40.01")
    assert ledger.state_of("b") is None
    ledger.reserve("b", "40.00")
    assert ledger.snapshot().available == D("0.00")
    assert_balanced(ledger)


def test_settled_spend_counts_against_cap_for_new_reservations():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "10")
    ledger.settle("a", "10")
    with pytest.raises(LedgerError):
        ledger.reserve("b", "0.01")
    assert_balanced(ledger)


def test_negative_cap_rejected():
    with pytest.raises(LedgerError):
        WorkflowCostLedger("-1.00")


def test_negative_hold_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "-1.00")
    assert ledger.state_of("a") is None


def test_negative_charge_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "5")
    with pytest.raises(LedgerError):
        ledger.settle("a", "-0.01")
    assert ledger.state_of("a") == "reserved"
    assert_balanced(ledger)


def test_duplicate_reservation_rejected_even_after_settlement():
    ledger = WorkflowCostLedger("100")
    ledger.reserve("a", "5")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "1")
    ledger.settle("a", "5")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "1")
    assert ledger.snapshot().reserved == D("0.00")
    assert_balanced(ledger)


def test_settle_unreserved_step_rejected():
    ledger = WorkflowCostLedger("100")
    with pytest.raises(LedgerError):
        ledger.settle("ghost", "1")
    assert ledger.audit_log == ()


def test_release_unreserved_step_rejected():
    ledger = WorkflowCostLedger("100")
    with pytest.raises(LedgerError):
        ledger.release("ghost")


def test_invalid_transitions_on_closed_steps_rejected():
    ledger = WorkflowCostLedger("100")
    ledger.reserve("a", "5")
    ledger.settle("a", "5")
    with pytest.raises(LedgerError):
        ledger.settle("a", "1")
    with pytest.raises(LedgerError):
        ledger.release("a")

    ledger.reserve("b", "5")
    ledger.release("b")
    with pytest.raises(LedgerError):
        ledger.settle("b", "1")
    with pytest.raises(LedgerError):
        ledger.release("b")
    assert_balanced(ledger)


def test_blank_step_id_rejected():
    ledger = WorkflowCostLedger("100")
    with pytest.raises(LedgerError):
        ledger.reserve("  ", "1")


def test_float_and_non_finite_amounts_rejected():
    with pytest.raises(LedgerError):
        WorkflowCostLedger(10.0)
    ledger = WorkflowCostLedger("100")
    with pytest.raises(LedgerError):
        ledger.reserve("a", 1.5)
    with pytest.raises(LedgerError):
        ledger.reserve("a", "NaN")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "Infinity")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "not-a-number")


def test_rejected_operations_leave_state_untouched():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    before = ledger.snapshot()
    before_audit = ledger.audit_log
    with pytest.raises(LedgerError):
        ledger.reserve("b", "7")
    with pytest.raises(LedgerError):
        ledger.settle("a", "-1")
    assert ledger.snapshot() == before
    assert ledger.audit_log == before_audit
    assert_balanced(ledger)


# ------------------------------------------------- C4: exact cent rounding


def test_amounts_round_half_up_to_cents():
    ledger = WorkflowCostLedger("10.005")  # 10.01
    assert ledger.workflow_cap_usd == D("10.01")
    ledger.reserve("a", "1.004")  # 1.00
    assert ledger.snapshot().reserved == D("1.00")
    ledger.settle("a", "1.005")  # 1.01, above hold by 0.01
    snap = ledger.snapshot()
    assert snap.settled == D("1.01")
    assert snap.available == D("9.00")
    assert_balanced(ledger)


def test_decimal_sums_are_exact_no_float_drift():
    ledger = WorkflowCostLedger("1.00")
    for i in range(10):
        ledger.reserve(f"s{i}", "0.10")
    assert ledger.snapshot().reserved == D("1.00")
    assert ledger.snapshot().available == D("0.00")
    assert_balanced(ledger)


def test_negative_cap_of_minus_0_004_rejected_before_rounding():
    # -0.004 rounds to -0.00, which is not below zero; sign must be checked first.
    with pytest.raises(LedgerError):
        WorkflowCostLedger("-0.004")


def test_negative_hold_of_minus_0_004_rejected_before_rounding():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", "-0.004")
    assert ledger.state_of("a") is None
    assert ledger.snapshot().reserved == D("0.00")


def test_negative_charge_of_minus_0_004_rejected_before_rounding():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(LedgerError):
        ledger.settle("a", "-0.004")
    assert ledger.state_of("a") == "reserved"
    assert_balanced(ledger)


def test_positive_sub_cent_hold_rounds_to_zero_and_is_allowed():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "0.004")
    assert ledger.snapshot().reserved == D("0.00")
    ledger.settle("a", "0.004")
    assert ledger.snapshot().settled == D("0.00")
    assert_balanced(ledger)


def test_decimal_input_accepted_and_integer_input_accepted():
    ledger = WorkflowCostLedger(Decimal("12.345"))
    assert ledger.workflow_cap_usd == D("12.35")
    ledger.reserve("a", 3)
    assert ledger.snapshot().reserved == D("3.00")
    assert_balanced(ledger)
