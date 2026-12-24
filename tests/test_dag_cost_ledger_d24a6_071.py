from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_d24a6_071 import (
    BudgetExceededError,
    DagCostLedger,
    DuplicateReservationError,
    InvalidTransitionError,
    LedgerError,
    UnreservedStepError,
)


def test_initial_snapshot_is_full_budget():
    ledger = DagCostLedger("10")
    assert ledger.snapshot() == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "0.00",
        "released": "0.00",
        "available": "10.00",
    }


def test_reserve_and_settle_with_partial_refund():
    ledger = DagCostLedger(Decimal("10.00"))
    assert ledger.reserve("build", "4.00") == Decimal("4.00")
    assert ledger.snapshot()["reserved"] == "4.00"
    assert ledger.snapshot()["available"] == "6.00"

    charge, refund = ledger.settle("build", "2.50")
    assert charge == Decimal("2.50")
    assert refund == Decimal("1.50")
    assert ledger.snapshot() == {
        "cap": "10.00",
        "reserved": "0.00",
        "settled": "2.50",
        "released": "1.50",
        "available": "7.50",
    }
    assert ledger.step_state("build") == "settled"


def test_settle_full_hold_has_no_refund():
    ledger = DagCostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", "5") == (Decimal("5.00"), Decimal("0.00"))
    assert ledger.released == Decimal("0.00")
    assert ledger.available == Decimal("0.00")


def test_exact_cent_rounding_half_up_on_inputs():
    ledger = DagCostLedger("1.005")
    assert ledger.cap == Decimal("1.01")
    assert ledger.reserve("a", "0.005") == Decimal("0.01")
    assert ledger.reserve("b", "0.004") == Decimal("0.00")
    assert ledger.settle("a", "0.014") == (Decimal("0.01"), Decimal("0.00"))
    assert ledger.snapshot()["settled"] == "0.01"


def test_decimal_sums_are_exact():
    ledger = DagCostLedger("1.00")
    for i in range(10):
        ledger.reserve(f"s{i}", "0.10")
    assert ledger.reserved == Decimal("1.00")
    assert ledger.available == Decimal("0.00")


def test_float_inputs_are_rejected():
    with pytest.raises(TypeError):
        DagCostLedger(10.0)
    ledger = DagCostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve("a", 0.1)
    with pytest.raises(TypeError):
        ledger.settle("a", 0.1)


def test_bool_inputs_are_rejected():
    with pytest.raises(TypeError):
        DagCostLedger(True)


def test_non_numeric_and_non_finite_inputs_are_rejected():
    with pytest.raises(ValueError):
        DagCostLedger("abc")
    with pytest.raises(ValueError):
        DagCostLedger("NaN")
    with pytest.raises(ValueError):
        DagCostLedger("Infinity")
    with pytest.raises(ValueError):
        DagCostLedger("1e40")
    with pytest.raises(TypeError):
        DagCostLedger(None)


def test_negative_amounts_are_rejected():
    with pytest.raises(ValueError):
        DagCostLedger("-1")
    ledger = DagCostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", "-0.01")
    ledger.reserve("a", "3")
    with pytest.raises(ValueError):
        ledger.settle("a", "-1")
    assert ledger.step_state("a") == "reserved"


def test_over_budget_reservation_is_refused():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "7")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "3.01")
    assert ledger.step_state("b") is None
    assert ledger.reserved == Decimal("7.00")
    ledger.reserve("b", "3")
    assert ledger.available == Decimal("0.00")


def test_settled_spend_counts_against_cap():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "10")
    ledger.settle("a", "6")
    with pytest.raises(BudgetExceededError):
        ledger.reserve("b", "4.01")
    ledger.reserve("b", "4")
    assert ledger.available == Decimal("0.00")


def test_settlement_above_hold_is_refused():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "2")
    with pytest.raises(BudgetExceededError):
        ledger.settle("a", "2.01")
    assert ledger.step_state("a") == "reserved"
    assert ledger.snapshot()["reserved"] == "2.00"


def test_duplicate_reservation_is_refused():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert ledger.reserved == Decimal("0.00")


def test_settling_unreserved_step_is_refused():
    ledger = DagCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("ghost", "1")
    assert ledger.audit_log() == []


def test_double_settlement_is_invalid_transition():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "3")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    assert ledger.settled == Decimal("1.00")


def test_cancel_releases_hold_and_blocks_settle():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "4")
    assert ledger.cancel("a") == Decimal("4.00")
    assert ledger.snapshot()["available"] == "10.00"
    assert ledger.snapshot()["released"] == "4.00"
    with pytest.raises(InvalidTransitionError):
        ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError):
        ledger.cancel("a")
    with pytest.raises(UnreservedStepError):
        ledger.cancel("missing")


def test_invalid_step_names_are_rejected():
    ledger = DagCostLedger("10")
    for bad in ["", "   ", None, 3]:
        with pytest.raises(ValueError):
            ledger.reserve(bad, "1")
        with pytest.raises(ValueError):
            ledger.settle(bad, "1")


def test_negative_cap_is_rejected():
    with pytest.raises(ValueError):
        DagCostLedger("-0.01")


def test_audit_log_is_ordered_and_copied():
    ledger = DagCostLedger("10")
    ledger.reserve("a", "5")
    ledger.reserve("b", "2")
    ledger.settle("a", "3")
    log = ledger.audit_log()
    assert [e["seq"] for e in log] == [1, 2, 3, 4]
    assert [(e["action"], e["step"], e["amount"]) for e in log] == [
        ("reserve", "a", "5.00"),
        ("reserve", "b", "2.00"),
        ("settle", "a", "3.00"),
        ("release", "a", "2.00"),
    ]
    log[0]["amount"] = "999"
    assert ledger.audit_log()[0]["amount"] == "5.00"


def test_rejected_operations_do_not_change_state_or_log():
    ledger = DagCostLedger("5")
    ledger.reserve("a", "5")
    before = (ledger.snapshot(), ledger.audit_log())
    for call in (
        lambda: ledger.reserve("b", "0.01"),
        lambda: ledger.reserve("a", "0.01"),
        lambda: ledger.settle("zzz", "1"),
    ):
        with pytest.raises(LedgerError):
            call()
    assert (ledger.snapshot(), ledger.audit_log()) == before


def test_snapshot_is_deterministic_and_ordered():
    def build():
        ledger = DagCostLedger("20")
        ledger.reserve("x", "3.333")
        ledger.settle("x", "1.11")
        return ledger.snapshot(), list(ledger.snapshot().keys())

    assert build() == build()
    assert build()[1] == ["cap", "reserved", "settled", "released", "available"]
