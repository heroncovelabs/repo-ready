from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d27n2_042 import (
    BudgetExceededError,
    DuplicateStepError,
    InvalidAmountError,
    LedgerError,
    UnreservedStepError,
    WorkflowCostLedger,
)

D = Decimal


def _balanced(ledger: WorkflowCostLedger) -> None:
    assert ledger.reconcile().balanced, ledger.reconcile()


def test_snapshot_initial_and_fields_are_decimal():
    ledger = WorkflowCostLedger("10")
    snap = ledger.snapshot()
    assert snap.cap == D("10.00")
    assert snap.reserved == D("0.00")
    assert snap.settled == D("0.00")
    assert snap.available == D("10.00")
    assert all(isinstance(v, Decimal) for v in (snap.cap, snap.reserved, snap.settled, snap.available))


def test_reserve_then_settle_below_hold_releases_remainder():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("a", D("4.00"))
    ledger.settle("a", D("1.25"))
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (D("0.00"), D("1.25"), D("8.75"))
    entry = ledger.audit_log[-1]
    assert (entry.action, entry.released, entry.excess) == ("settle", D("2.75"), D("0.00"))
    _balanced(ledger)


def test_settle_exactly_at_hold_releases_nothing():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "3")
    ledger.settle("a", "3")
    assert ledger.audit_log[-1].released == D("0.00")
    assert ledger.snapshot().available == D("7.00")
    _balanced(ledger)


def test_settle_above_hold_accepted_when_free_budget_covers_excess():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "2")  # open hold stays reserved; free = 10 - 6 = 4
    ledger.settle("a", "5.50")  # excess 1.50 <= free 4.00
    snap = ledger.snapshot()
    assert snap.reserved == D("2.00")
    assert snap.settled == D("5.50")
    assert snap.available == D("2.50")
    assert ledger.audit_log[-1].excess == D("1.50")
    _balanced(ledger)


def test_settle_above_hold_refused_when_excess_exceeds_free_budget():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "5")  # free = 1.00
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "5.01")  # excess 1.01 > free 1.00
    # refused settlement leaves the hold open and the ledger unchanged
    assert ledger.snapshot().reserved == D("9.00")
    assert ledger.snapshot().settled == D("0.00")
    _balanced(ledger)
    ledger.settle("a", "5.00")  # exactly covered: excess 1.00 == free 1.00
    assert ledger.snapshot().available == D("0.00")
    _balanced(ledger)


def test_release_returns_whole_hold():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6.00")
    ledger.release("a")
    snap = ledger.snapshot()
    assert (snap.reserved, snap.settled, snap.available) == (D("0.00"), D("0.00"), D("10.00"))
    assert ledger.audit_log[-1].released == D("6.00")
    _balanced(ledger)


def test_reconciliation_after_every_kind_of_step():
    ledger = WorkflowCostLedger("20")
    _balanced(ledger)
    ledger.reserve("below", "5")
    _balanced(ledger)
    ledger.reserve("exact", "4")
    _balanced(ledger)
    ledger.reserve("above", "3")
    _balanced(ledger)
    ledger.reserve("released", "2")
    _balanced(ledger)
    ledger.reserve("open", "1")
    _balanced(ledger)
    ledger.settle("below", "2")
    _balanced(ledger)
    ledger.settle("exact", "4")
    _balanced(ledger)
    ledger.settle("above", "3.75")  # excess 0.75 counted
    _balanced(ledger)
    ledger.release("released")
    _balanced(ledger)
    rec = ledger.reconcile()
    assert rec.holds == D("15.00")
    assert rec.excess == D("0.75")
    assert rec.settled == D("9.75")
    assert rec.released == D("5.00")  # 3 refunded on "below" + 2 released
    assert rec.still_on_hold == D("1.00")
    assert rec.holds + rec.excess == rec.settled + rec.released + rec.still_on_hold


def test_cent_rounding_half_up_on_hold_and_charge():
    ledger = WorkflowCostLedger("1.00")
    ledger.reserve("a", "0.005")  # rounds half-up to 0.01
    assert ledger.snapshot().reserved == D("0.01")
    ledger.settle("a", "0.014")  # rounds to 0.01, releases 0.00
    assert ledger.snapshot().settled == D("0.01")
    assert ledger.audit_log[-1].released == D("0.00")
    ledger.reserve("b", "0.015")  # rounds to 0.02
    assert ledger.snapshot().reserved == D("0.02")
    _balanced(ledger)


def test_cap_rounds_to_cents():
    assert WorkflowCostLedger("2.005").snapshot().cap == D("2.01")


def test_float_bool_and_nonfinite_rejected():
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger(10.0)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", 1.5)
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", True)
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", "NaN")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", "Infinity")
    with pytest.raises(InvalidAmountError):
        ledger.reserve("a", "not-a-number")
    ledger.reserve("a", "1")
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", 0.5)


# -0.004 must be refused as a sign error before rounding; rounding it gives -0.00,
# which is not below zero and would otherwise slip past a later check.
@pytest.mark.parametrize("bad", ["-0.004", "-0.005", "-0.01", "-1", -1, D("-0.004")])
def test_negative_cap_refused_before_rounding(bad):
    with pytest.raises(InvalidAmountError):
        WorkflowCostLedger(bad)


def test_negative_hold_refused_before_rounding():
    ledger = WorkflowCostLedger("10")
    for bad in ("-0.004", D("-0.004"), "-0.005", -2):
        with pytest.raises(InvalidAmountError):
            ledger.reserve("a", bad)
    assert len(ledger.audit_log) == 1  # only the open entry
    assert ledger.snapshot().reserved == D("0.00")


def test_negative_charge_refused_before_rounding():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    for bad in ("-0.004", D("-0.004"), "-0.5"):
        with pytest.raises(InvalidAmountError):
            ledger.settle("a", bad)
    # the step still holds its reservation
    assert ledger.snapshot().reserved == D("1.00")
    _balanced(ledger)


def test_zero_amounts_allowed():
    ledger = WorkflowCostLedger("0")
    ledger.reserve("a", "0")
    ledger.settle("a", "0")
    assert ledger.snapshot().available == D("0.00")
    _balanced(ledger)


def test_over_budget_reserve_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "7")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "3.01")
    assert ledger.snapshot().reserved == D("7.00")
    ledger.reserve("b", "3")  # exactly fills the cap
    assert ledger.snapshot().available == D("0.00")
    _balanced(ledger)


def test_settled_spend_counts_against_cap_for_new_holds():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "8")
    ledger.settle("a", "8")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "2.01")
    ledger.reserve("b", "2")
    _balanced(ledger)


def test_duplicate_step_reservation_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("a", "1")  # settled steps cannot be re-reserved
    ledger.reserve("r", "1")
    ledger.release("r")
    with pytest.raises(DuplicateStepError):
        ledger.reserve("r", "1")
    _balanced(ledger)


def test_settle_unreserved_step_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("ghost", "1")


def test_settle_twice_refused():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")


def test_release_unreserved_or_closed_step_refused():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.release("ghost")
    ledger.reserve("a", "1")
    ledger.release("a")
    with pytest.raises(UnreservedStepError):
        ledger.release("a")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "0")


def test_invalid_step_id_refused():
    ledger = WorkflowCostLedger("10")
    for bad in ("", "   ", None, 3):
        with pytest.raises(InvalidAmountError):
            ledger.reserve(bad, "1")


def test_errors_are_ledger_errors():
    assert issubclass(BudgetExceededError, LedgerError)
    assert issubclass(DuplicateStepError, LedgerError)
    assert issubclass(UnreservedStepError, LedgerError)
    assert issubclass(InvalidAmountError, LedgerError)


def test_audit_log_is_ordered_and_deterministic():
    def run() -> tuple:
        ledger = WorkflowCostLedger("10")
        ledger.reserve("a", "4")
        ledger.reserve("b", "3")
        ledger.settle("a", "2.5")
        ledger.release("b")
        return ledger.audit_log

    first, second = run(), run()
    assert first == second
    assert [e.sequence for e in first] == [1, 2, 3, 4, 5]
    assert [e.action for e in first] == ["open", "reserve", "reserve", "settle", "release"]
    assert [e.step_id for e in first] == [None, "a", "b", "a", "b"]


def test_refused_operations_are_not_logged():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    before = ledger.audit_log
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "0.01")
    with pytest.raises(InvalidAmountError):
        ledger.settle("a", "-0.004")
    assert ledger.audit_log == before


def test_snapshot_is_deterministic():
    def run():
        ledger = WorkflowCostLedger("3.333")
        ledger.reserve("a", "1.111")
        ledger.settle("a", "1.2345")
        return ledger.snapshot()

    assert run() == run()
