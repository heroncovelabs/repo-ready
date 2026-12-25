from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d25o2_153 import (
    BalanceSnapshot,
    CostLedger,
    DuplicateReservationError,
    OverBudgetError,
    UnreservedStepError,
)


def _balances(ledger):
    return tuple(ledger.snapshot().to_dict().values())


def test_new_ledger_snapshot():
    ledger = CostLedger("10")
    assert ledger.snapshot() == BalanceSnapshot(
        Decimal("10.00"), Decimal("0.00"), Decimal("0.00"), Decimal("10.00")
    )
    assert _balances(ledger) == ("10.00", "0.00", "0.00", "10.00")
    assert ledger.audit_log() == ()
    assert ledger.released == Decimal("0")


@pytest.mark.parametrize(
    ("raw", "cents"),
    [("0.005", "0.01"), ("0.004", "0.00"), ("1.015", "1.02"), ("2.675", "2.68"), ("-0", "0.00")],
)
def test_exact_cent_rounding(raw, cents):
    ledger = CostLedger("10")
    assert str(ledger.reserve("a", raw).amount) == cents


@pytest.mark.parametrize("cap", ["10.005", "10.009"])
def test_sub_cent_cap_is_rounded_down(cap):
    ledger = CostLedger(cap)
    assert str(ledger.snapshot().cap) == "10.00"
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", "10.01")
    ledger.reserve("a", "10.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "10.01")


def test_cent_sums_are_exact():
    ledger = CostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, Decimal("0.10"))
    assert _balances(ledger) == ("0.30", "0.30", "0.00", "0.00")


def test_large_amounts_stay_exact():
    ledger = CostLedger("1000000000000000000000000000000.00")
    ledger.reserve("a", "0.01")
    assert str(ledger.snapshot().available) == "999999999999999999999999999999.99"


def test_partial_refund_on_settlement():
    ledger = CostLedger("10")
    ledger.reserve("a", "4.00")
    entry = ledger.settle("a", "1.25")
    assert entry.released == Decimal("2.75")
    assert ledger.released == Decimal("2.75")
    assert _balances(ledger) == ("10.00", "0.00", "1.25", "8.75")


def test_zero_charge_releases_whole_hold():
    ledger = CostLedger("5")
    ledger.reserve("a", 5)
    assert ledger.settle("a", 0).released == Decimal("5.00")
    assert _balances(ledger) == ("5.00", "0.00", "0.00", "5.00")


def test_overrun_within_cap_is_booked():
    ledger = CostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    entry = ledger.settle("a", "7.00")
    assert entry.released == Decimal("0")
    assert _balances(ledger) == ("10.00", "3.00", "7.00", "0.00")


def test_overrun_past_cap_is_refused_and_hold_stays_open():
    ledger = CostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "3")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "7.01")
    assert _balances(ledger) == ("10.00", "7.00", "0.00", "3.00")
    assert len(ledger.audit_log()) == 2
    assert ledger.settle("a", "4").sequence == 3


def test_over_budget_reservation_is_refused():
    ledger = CostLedger("1.00")
    ledger.reserve("a", "0.60")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "0.41")
    assert _balances(ledger) == ("1.00", "0.60", "0.00", "0.40")
    assert len(ledger.audit_log()) == 1
    ledger.reserve("b", "0.40")
    assert _balances(ledger) == ("1.00", "1.00", "0.00", "0.00")


def test_duplicate_reservation_is_refused_even_after_settlement():
    ledger = CostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert len(ledger.audit_log()) == 2


def test_settling_unreserved_or_settled_step_is_refused():
    ledger = CostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert _balances(ledger) == ("10.00", "0.00", "1.00", "9.00")


@pytest.mark.parametrize("bad", ["-1", "-0.001", "NaN", "Infinity", "abc", "1e999999999"])
def test_invalid_values_are_refused(bad):
    with pytest.raises(ValueError):
        CostLedger(bad)
    ledger = CostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert _balances(ledger) == ("10.00", "1.00", "0.00", "9.00")


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_non_decimal_types_are_refused(bad):
    with pytest.raises(TypeError):
        CostLedger(bad)
    with pytest.raises(TypeError):
        CostLedger("10").reserve("a", bad)


def test_non_string_step_id_is_refused():
    ledger = CostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve(1, "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.reserve("b", "2")
        ledger.settle("b", "1.50")
        return [entry.to_dict() for entry in ledger.audit_log()]

    log = run()
    assert log == run()
    assert [(e["sequence"], e["action"], e["step_id"]) for e in log] == [
        (1, "reserve", "a"),
        (2, "reserve", "b"),
        (3, "settle", "b"),
    ]
    assert log[-1] == {
        "sequence": 3,
        "action": "settle",
        "step_id": "b",
        "amount": "1.50",
        "released": "0.50",
        "cap": "10.00",
        "reserved": "3.00",
        "settled": "1.50",
        "available": "5.50",
    }
