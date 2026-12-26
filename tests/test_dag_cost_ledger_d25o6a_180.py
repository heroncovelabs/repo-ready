from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d25o6a_180 import (
    BudgetExceededError,
    LedgerError,
    WorkflowCostLedger,
)


def D(s: str) -> Decimal:
    return Decimal(s)


def make(cap: str = "100.00") -> WorkflowCostLedger:
    return WorkflowCostLedger(workflow_cap_usd=D(cap))


def assert_reconciled(ledger: WorkflowCostLedger) -> None:
    report = ledger.reconcile()
    assert report.balanced, report


# -- C1: Decimal bookkeeping -------------------------------------------------

def test_snapshot_starts_with_full_cap_available():
    snap = make("50").snapshot()
    assert (snap.cap, snap.reserved, snap.settled, snap.available) == (
        D("50.00"), D("0.00"), D("0.00"), D("50.00"))


def test_values_are_stored_as_decimal_cents():
    ledger = make("10")
    ledger.reserve("a", D("1.5"))
    snap = ledger.snapshot()
    assert isinstance(snap.reserved, Decimal)
    assert snap.reserved == D("1.50")
    assert snap.available == D("8.50")


def test_int_amounts_are_accepted():
    ledger = make("10")
    ledger.reserve("a", 3)
    assert ledger.snapshot().reserved == D("3.00")


@pytest.mark.parametrize("bad", [0.1, "1.00", None, float("nan"), float("inf"), True])
def test_non_decimal_or_non_finite_amounts_rejected(bad):
    ledger = make("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", bad)
    assert ledger.audit_log == ()


def test_negative_amount_rejected():
    ledger = make("10")
    with pytest.raises(LedgerError, match="negative"):
        ledger.reserve("a", D("-0.01"))


def test_negative_cap_rejected():
    with pytest.raises(LedgerError):
        WorkflowCostLedger(workflow_cap_usd=D("-1"))


# -- exact cent rounding -------------------------------------------------------

def test_hold_rounds_half_up_to_cent():
    ledger = make("10")
    ledger.reserve("a", D("0.005"))
    assert ledger.snapshot().reserved == D("0.01")


def test_hold_below_half_cent_rounds_down():
    ledger = make("10")
    ledger.reserve("a", D("0.004"))
    assert ledger.snapshot().reserved == D("0.00")


def test_rounding_is_exact_no_float_drift():
    ledger = make("1.00")
    ledger.reserve("a", D("0.10"))
    ledger.reserve("b", D("0.20"))
    ledger.settle("a", D("0.10"))
    ledger.settle("b", D("0.20"))
    snap = ledger.snapshot()
    assert snap.settled == D("0.30")
    assert snap.available == D("0.70")
    assert_reconciled(ledger)


def test_settle_actual_rounds_half_up_before_refund():
    ledger = make("10")
    ledger.reserve("a", D("2.00"))
    ledger.settle("a", D("1.005"))  # -> 1.01 charged, 0.99 refunded
    snap = ledger.snapshot()
    assert snap.settled == D("1.01")
    assert snap.available == D("8.99")
    assert_reconciled(ledger)


# -- partial refunds on settlement ---------------------------------------------

def test_settle_below_hold_refunds_remainder():
    ledger = make("10")
    ledger.reserve("a", D("5.00"))
    snap = ledger.snapshot()
    assert snap.reserved == D("5.00")
    ledger.settle("a", D("3.25"))
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        D("0.00"), D("3.25"), D("6.75"))
    assert_reconciled(ledger)


def test_settle_below_hold_records_release_remainder_audit():
    ledger = make("10")
    ledger.reserve("a", D("5.00"))
    ledger.settle("a", D("3.25"))
    actions = [(e.action, e.amount) for e in ledger.audit_log]
    assert actions == [
        ("reserve", D("5.00")),
        ("settle", D("3.25")),
        ("release_remainder", D("1.75")),
    ]


def test_settle_zero_refunds_full_hold():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("0"))
    snap = ledger.snapshot()
    assert snap.settled == D("0.00")
    assert snap.available == D("10.00")
    assert_reconciled(ledger)


def test_release_returns_full_hold():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.release("a")
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        D("0.00"), D("0.00"), D("10.00"))
    assert_reconciled(ledger)


# -- settle exactly at hold ----------------------------------------------------

def test_settle_exactly_at_hold_has_no_refund_entry():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("4.00"))
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        D("0.00"), D("4.00"), D("6.00"))
    assert [e.action for e in ledger.audit_log] == ["reserve", "settle"]
    assert_reconciled(ledger)


# -- charge above hold ---------------------------------------------------------

def test_settle_above_hold_accepted_when_free_budget_covers_excess():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.reserve("b", D("2.00"))  # free budget now 4.00
    ledger.settle("a", D("5.50"))   # excess 1.50 fits in free budget 4.00
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        D("2.00"), D("5.50"), D("2.50"))
    assert ledger.reconcile().excess == D("1.50")
    assert_reconciled(ledger)


def test_settle_above_hold_exactly_free_budget_accepted():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("10.00"))  # excess 6.00 == free budget 6.00
    assert ledger.snapshot().available == D("0.00")
    assert_reconciled(ledger)


def test_settle_above_hold_refused_when_excess_exceeds_free_budget():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.reserve("b", D("5.00"))  # available = 10 - 4 - 5 = 1.00
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("5.01"))  # excess 1.01 > 1.00
    # refused: step still open, nothing changed
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        D("9.00"), D("0.00"), D("1.00"))
    assert ledger.reconcile().excess == D("0.00")
    assert [e.action for e in ledger.audit_log] == ["reserve", "reserve"]
    assert_reconciled(ledger)
    ledger.settle("a", D("5.00"))  # excess exactly 1.00 is accepted
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (
        D("5.00"), D("5.00"), D("0.00"))
    assert_reconciled(ledger)


def test_settle_above_hold_never_pushes_commitments_past_cap():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.reserve("b", D("5.00"))
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", D("9.00"))  # would commit 9 + 5 = 14 > 10
    assert ledger.snapshot().available >= D("0.00")
    assert_reconciled(ledger)


def test_settle_above_hold_counts_excess_in_reconciliation():
    ledger = make("20")
    ledger.reserve("a", D("3.00"))
    ledger.settle("a", D("3.75"))
    report = ledger.reconcile()
    assert report.holds == D("3.00")
    assert report.excess == D("0.75")
    assert report.settled == D("3.75")
    assert report.released == D("0.00")
    assert report.on_hold == D("0.00")
    assert report.balanced


def test_mixed_steps_reconcile_after_each_step_kind():
    ledger = make("30")
    assert_reconciled(ledger)
    ledger.reserve("below", D("5.00"))
    assert_reconciled(ledger)
    ledger.reserve("exact", D("5.00"))
    assert_reconciled(ledger)
    ledger.reserve("above", D("5.00"))
    assert_reconciled(ledger)
    ledger.reserve("open", D("5.00"))
    assert_reconciled(ledger)
    ledger.settle("below", D("2.00"))      # charged below hold
    assert_reconciled(ledger)
    ledger.settle("exact", D("5.00"))      # exactly at hold
    assert_reconciled(ledger)
    ledger.settle("above", D("6.00"))      # above hold, excess 1.00
    assert_reconciled(ledger)
    ledger.release("open")                 # released
    assert_reconciled(ledger)
    r = ledger.reconcile()
    assert (r.holds, r.excess, r.settled, r.released, r.on_hold) == (
        D("20.00"), D("1.00"), D("13.00"), D("8.00"), D("0.00"))
    assert ledger.snapshot().available == D("17.00")


def test_still_open_hold_reconciles():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    r = ledger.reconcile()
    assert r.on_hold == D("4.00")
    assert r.balanced


# -- C2: over-commit, duplicates, invalid transitions --------------------------

def test_reserve_past_cap_refused():
    ledger = make("10")
    ledger.reserve("a", D("7.00"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", D("3.01"))
    assert "b" not in [e.step_id for e in ledger.audit_log]
    assert ledger.snapshot().available == D("3.00")
    assert_reconciled(ledger)


def test_reserve_exactly_cap_accepted():
    ledger = make("10")
    ledger.reserve("a", D("10.00"))
    assert ledger.snapshot().available == D("0.00")


def test_settled_spend_counts_against_cap_for_new_reservations():
    ledger = make("10")
    ledger.reserve("a", D("6.00"))
    ledger.settle("a", D("6.00"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", D("4.01"))
    ledger.reserve("b", D("4.00"))
    assert_reconciled(ledger)


def test_negative_reserve_rejected():
    ledger = make("10")
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("-1.00"))


def test_negative_settle_rejected():
    ledger = make("10")
    ledger.reserve("a", D("1.00"))
    with pytest.raises(LedgerError, match="negative"):
        ledger.settle("a", D("-1.00"))
    assert ledger.snapshot().reserved == D("1.00")


def test_duplicate_step_reservation_rejected():
    ledger = make("10")
    ledger.reserve("a", D("1.00"))
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", D("1.00"))
    assert ledger.snapshot().reserved == D("1.00")
    assert_reconciled(ledger)


def test_duplicate_reservation_after_settlement_rejected():
    ledger = make("10")
    ledger.reserve("a", D("1.00"))
    ledger.settle("a", D("1.00"))
    with pytest.raises(LedgerError, match="already has a reservation"):
        ledger.reserve("a", D("1.00"))


def test_settle_unreserved_step_rejected():
    ledger = make("10")
    with pytest.raises(LedgerError, match="unreserved"):
        ledger.settle("ghost", D("1.00"))
    assert ledger.audit_log == ()


def test_release_unreserved_step_rejected():
    ledger = make("10")
    with pytest.raises(LedgerError, match="unreserved"):
        ledger.release("ghost")


def test_double_settle_rejected():
    ledger = make("10")
    ledger.reserve("a", D("2.00"))
    ledger.settle("a", D("1.00"))
    with pytest.raises(LedgerError, match="already settled"):
        ledger.settle("a", D("1.00"))
    assert ledger.snapshot().settled == D("1.00")
    assert_reconciled(ledger)


def test_settle_after_release_rejected():
    ledger = make("10")
    ledger.reserve("a", D("2.00"))
    ledger.release("a")
    with pytest.raises(LedgerError, match="already released"):
        ledger.settle("a", D("1.00"))


def test_release_after_settle_rejected():
    ledger = make("10")
    ledger.reserve("a", D("2.00"))
    ledger.settle("a", D("1.00"))
    with pytest.raises(LedgerError, match="already settled"):
        ledger.release("a")


def test_double_release_rejected():
    ledger = make("10")
    ledger.reserve("a", D("2.00"))
    ledger.release("a")
    with pytest.raises(LedgerError, match="already released"):
        ledger.release("a")


@pytest.mark.parametrize("bad_id", ["", "   ", None, 7])
def test_invalid_step_id_rejected(bad_id):
    ledger = make("10")
    with pytest.raises(LedgerError):
        ledger.reserve(bad_id, D("1.00"))


# -- C3: deterministic snapshots and ordered audit log -------------------------

def test_audit_log_is_ordered_with_snapshots():
    ledger = make("10")
    ledger.reserve("a", D("4.00"))
    ledger.reserve("b", D("3.00"))
    ledger.settle("a", D("2.50"))
    log = ledger.audit_log
    assert [e.sequence for e in log] == [1, 2, 3, 4]
    assert [(e.action, e.step_id) for e in log] == [
        ("reserve", "a"), ("reserve", "b"), ("settle", "a"), ("release_remainder", "a"),
    ]
    assert log[1].snapshot.available == D("3.00")
    assert log[2].snapshot.settled == D("2.50")
    assert log[3].snapshot.available == D("4.50")


def test_refused_operations_leave_no_audit_entry():
    ledger = make("5")
    ledger.reserve("a", D("5.00"))
    before = ledger.audit_log
    with pytest.raises(LedgerError):
        ledger.reserve("a", D("1.00"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", D("1.00"))
    with pytest.raises(LedgerError):
        ledger.settle("zzz", D("1.00"))
    assert ledger.audit_log == before


def test_snapshot_dict_is_deterministic_strings():
    ledger = make("10")
    ledger.reserve("a", D("1.5"))
    assert ledger.snapshot().to_dict() == {
        "cap": "10.00", "reserved": "1.50", "settled": "0.00", "available": "8.50",
    }


def test_same_operations_produce_identical_logs():
    def run():
        ledger = make("10")
        ledger.reserve("a", D("3.333"))
        ledger.settle("a", D("3.335"))
        ledger.reserve("b", D("2.00"))
        ledger.release("b")
        return ledger.audit_log

    assert run() == run()


def test_audit_log_is_immutable_view():
    ledger = make("10")
    ledger.reserve("a", D("1.00"))
    assert isinstance(ledger.audit_log, tuple)
