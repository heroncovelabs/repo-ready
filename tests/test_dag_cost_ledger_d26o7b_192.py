from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d26o7b_192 import (
    DuplicateStepError,
    InvalidAmountError,
    InvalidTransitionError,
    OverBudgetError,
    UnknownStepError,
    WorkflowCostLedger,
    to_cents,
)


def assert_balanced(ledger: WorkflowCostLedger) -> None:
    report = ledger.reconcile()
    assert report.balanced, report
    assert report.holds_total + report.excess_total == (
        report.settled_total + report.released_total + report.on_hold_total
    )


# -- C1: Decimal arithmetic and balances ------------------------------------

def test_snapshot_tracks_cap_reserved_settled_available_in_decimal():
    ledger = WorkflowCostLedger("10.00")
    snap = ledger.reserve("a", "3.25")
    assert snap.cap == Decimal("10.00")
    assert snap.reserved == Decimal("3.25")
    assert snap.settled == Decimal("0.00")
    assert snap.available == Decimal("6.75")
    assert all(isinstance(v, Decimal) for v in (snap.cap, snap.reserved, snap.settled, snap.available))


def test_float_amounts_are_rejected_for_cap_and_holds():
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger(10.0)
    ledger = WorkflowCostLedger(10)
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", 1.5)


def test_fractional_cents_do_not_leak_float_error():
    # 0.1 + 0.2 is 0.3 exactly in Decimal; float would give 0.30000000000000004.
    ledger = WorkflowCostLedger("1")
    ledger.reserve("a", "0.1")
    snap = ledger.reserve("b", "0.2")
    assert snap.reserved == Decimal("0.30")


# -- C4: exact cent rounding -------------------------------------------------

def test_rounding_half_up_at_exact_half_cent():
    assert to_cents("0.005") == Decimal("0.01")
    assert to_cents("0.015") == Decimal("0.02")
    assert to_cents("2.675") == Decimal("2.68")


def test_rounding_below_half_cent_goes_down():
    assert to_cents("0.004") == Decimal("0.00")
    assert to_cents("1.234") == Decimal("1.23")


def test_rounding_applies_to_holds_and_settlements():
    ledger = WorkflowCostLedger("100")
    ledger.reserve("a", "0.005")  # hold becomes 0.01
    snap = ledger.settle("a", "0.004")  # charge becomes 0.00, refund 0.01
    assert snap.settled == Decimal("0.00")
    assert snap.available == Decimal("100.00")
    assert_balanced(ledger)


def test_negative_amounts_are_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", "-0.01")
    with pytest.raises(InvalidAmountError):
        to_cents(Decimal("-0.004"))  # negative even though it would round to zero


def test_non_finite_and_malformed_amounts_are_rejected():
    ledger = WorkflowCostLedger("10")
    for bad in ("NaN", "Infinity", "abc", "1e", ""):
        with pytest.raises(InvalidAmountError):
            ledger.reserve("a", bad)


# -- C2: over-commit, duplicates, invalid transitions ------------------------

def test_reserve_past_cap_is_refused_and_leaves_state_unchanged():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    before = ledger.snapshot()
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "4.01")
    assert ledger.snapshot() == before
    assert len(ledger.audit_log()) == 1
    assert_balanced(ledger)


def test_reserve_exactly_to_cap_is_allowed():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "6.00")
    snap = ledger.reserve("b", "4.00")
    assert snap.available == Decimal("0.00")
    assert_balanced(ledger)


def test_reserve_counts_settled_spend_against_cap():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "5.00")
    ledger.settle("a", "5.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "5.01")
    ledger.reserve("b", "5.00")
    assert_balanced(ledger)


def test_negative_cap_is_rejected():
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger("-1.00")


def test_duplicate_step_reservation_is_rejected_even_after_settlement():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")
    assert_balanced(ledger)


def test_settling_unreserved_step_is_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnknownStepError):
        ledger.settle("ghost", "1")
    assert ledger.audit_log() == ()


def test_settling_twice_is_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    assert_balanced(ledger)


def test_releasing_settled_step_is_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.release("a")


def test_settling_released_step_is_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    ledger.release("a")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.release("a")
    assert_balanced(ledger)


def test_negative_charge_is_rejected_and_step_stays_open():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", "-1")
    assert ledger.step_state("a") == "open"
    assert_balanced(ledger)


# -- Partial refunds on settlement ------------------------------------------

def test_settle_below_hold_refunds_remainder():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4.00")
    snap = ledger.settle("a", "1.25")
    assert snap.reserved == Decimal("0.00")
    assert snap.settled == Decimal("1.25")
    assert snap.available == Decimal("8.75")
    entry = ledger.audit_log()[-1]
    assert entry.released == Decimal("2.75")
    assert entry.excess == Decimal("0.00")
    assert_balanced(ledger)


def test_settle_to_zero_refunds_full_hold():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4.00")
    snap = ledger.settle("a", "0")
    assert snap.available == Decimal("10.00")
    assert_balanced(ledger)


# -- Charge exactly at hold --------------------------------------------------

def test_settle_exactly_at_hold_has_no_refund_or_excess():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4.00")
    snap = ledger.settle("a", "4.00")
    assert snap.settled == Decimal("4.00")
    assert snap.available == Decimal("6.00")
    entry = ledger.audit_log()[-1]
    assert entry.released == Decimal("0.00")
    assert entry.excess == Decimal("0.00")
    assert_balanced(ledger)


# -- Charge above hold -------------------------------------------------------

def test_settle_above_hold_accepted_when_free_budget_covers_excess():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "4.00")
    snap = ledger.settle("a", "5.50")
    assert snap.settled == Decimal("5.50")
    assert snap.reserved == Decimal("0.00")
    assert snap.available == Decimal("4.50")
    entry = ledger.audit_log()[-1]
    assert entry.excess == Decimal("1.50")
    assert entry.released == Decimal("0.00")
    report = ledger.reconcile()
    assert report.excess_total == Decimal("1.50")
    assert report.holds_total + report.excess_total == Decimal("5.50")
    assert_balanced(ledger)


def test_settle_above_hold_refused_when_free_budget_cannot_cover_excess():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "4.00")
    ledger.reserve("b", "5.00")  # 1.00 free left after both holds
    before = ledger.snapshot()
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
    assert ledger.snapshot() == before
    assert ledger.step_state("a") == "open"
    assert_balanced(ledger)


def test_settle_above_hold_exactly_covered_by_free_budget_is_accepted():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "4.00")
    ledger.reserve("b", "5.00")
    snap = ledger.settle("a", "5.00")  # excess 1.00 == free 1.00
    assert snap.available == Decimal("0.00")
    assert_balanced(ledger)


def test_excess_counts_settled_spend_already_committed():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "1.00")
    ledger.settle("a", "6.00")  # excess 5.00, free 9.00 -> accepted; settled 6.00
    ledger.reserve("b", "2.00")  # committed 8.00
    with pytest.raises(OverBudgetError):
        ledger.settle("b", "4.01")  # free for b = 10 - 6 = 4.00 < 4.01
    assert ledger.step_state("b") == "open"
    snap = ledger.settle("b", "4.00")  # excess 2.00 == free 4.00
    assert snap.available == Decimal("0.00")
    assert_balanced(ledger)


# -- Released (explicit release of an open hold) -----------------------------

def test_release_returns_full_hold_to_budget():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "3.00")
    snap = ledger.release("a")
    assert snap.reserved == Decimal("0.00")
    assert snap.available == Decimal("10.00")
    assert ledger.audit_log()[-1].action == "release"
    assert_balanced(ledger)


# -- Still open --------------------------------------------------------------

def test_open_hold_is_reconciled_as_on_hold():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "3.00")
    report = ledger.reconcile()
    assert report.on_hold_total == Decimal("3.00")
    assert report.settled_total == Decimal("0.00")
    assert report.released_total == Decimal("0.00")
    assert_balanced(ledger)


# -- Reconcile after every kind of step, mixed workflow ----------------------

def test_reconcile_after_each_step_kind_in_one_workflow():
    ledger = WorkflowCostLedger("20.00")
    assert_balanced(ledger)
    ledger.reserve("below", "4.00")
    assert_balanced(ledger)
    ledger.reserve("exact", "3.00")
    assert_balanced(ledger)
    ledger.reserve("above", "2.00")
    assert_balanced(ledger)
    ledger.reserve("released", "1.00")
    assert_balanced(ledger)
    ledger.reserve("open", "2.50")
    assert_balanced(ledger)

    ledger.settle("below", "1.10")
    assert_balanced(ledger)
    ledger.settle("exact", "3.00")
    assert_balanced(ledger)
    ledger.settle("above", "2.75")
    assert_balanced(ledger)
    ledger.release("released")
    assert_balanced(ledger)

    report = ledger.reconcile()
    assert report.holds_total == Decimal("12.50")
    assert report.excess_total == Decimal("0.75")
    assert report.settled_total == Decimal("6.85")
    assert report.released_total == Decimal("3.90")  # 2.90 refund + 1.00 release
    assert report.on_hold_total == Decimal("2.50")
    assert report.holds_total + report.excess_total == (
        report.settled_total + report.released_total + report.on_hold_total
    )


# -- C3: deterministic snapshots and ordered audit log -----------------------

def test_audit_log_is_ordered_with_sequence_numbers():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2.00")
    ledger.reserve("b", "1.00")
    ledger.settle("a", "1.50")
    ledger.release("b")
    log = ledger.audit_log()
    assert [e.seq for e in log] == [1, 2, 3, 4]
    assert [(e.action, e.step_id) for e in log] == [
        ("reserve", "a"),
        ("reserve", "b"),
        ("settle", "a"),
        ("release", "b"),
    ]


def test_refused_operations_are_not_logged():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")
    assert len(ledger.audit_log()) == 1


def test_identical_sequences_produce_identical_snapshots_and_logs():
    def run() -> tuple:
        ledger = WorkflowCostLedger("12.34")
        snaps = [ledger.reserve("x", "1.11"), ledger.reserve("y", "2.22")]
        snaps.append(ledger.settle("x", "1.20"))
        snaps.append(ledger.settle("y", "2.22"))
        return tuple(snaps), ledger.audit_log()

    assert run() == run()


def test_snapshot_is_frozen_value_object():
    ledger = WorkflowCostLedger("10")
    snap = ledger.snapshot()
    with pytest.raises(AttributeError):
        snap.reserved = Decimal("1")  # type: ignore[misc]
