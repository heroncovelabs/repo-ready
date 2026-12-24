from decimal import Decimal

import pytest

from repo_ready.dag_cost_ledger_m23_b11 import (
    DuplicateReservationError,
    InvalidTransitionError,
    OverBudgetError,
    UnreservedStepError,
    WorkflowCostLedger,
)


def D(s):
    return Decimal(s)


def test_snapshot_starts_with_full_budget_available():
    ledger = WorkflowCostLedger("100.00")
    assert ledger.snapshot() == {
        "cap_usd": D("100.00"),
        "reserved_usd": D("0.00"),
        "settled_usd": D("0.00"),
        "available_usd": D("100.00"),
    }


def test_reserve_then_settle_full_charge():
    ledger = WorkflowCostLedger(D("10"))
    assert ledger.reserve("build", D("4.00")) == D("4.00")
    snap = ledger.snapshot()
    assert snap["reserved_usd"] == D("4.00")
    assert snap["available_usd"] == D("6.00")

    result = ledger.settle("build", D("4.00"))
    assert result == {"reserved": D("4.00"), "charged": D("4.00"), "released": D("0.00")}
    snap = ledger.snapshot()
    assert snap["reserved_usd"] == D("0.00")
    assert snap["settled_usd"] == D("4.00")
    assert snap["available_usd"] == D("6.00")


def test_partial_refund_on_settlement_releases_remainder():
    ledger = WorkflowCostLedger(D("10.00"))
    ledger.reserve("test", D("5.00"))
    result = ledger.settle("test", D("3.25"))
    assert result["released"] == D("1.75")
    snap = ledger.snapshot()
    assert snap["settled_usd"] == D("3.25")
    assert snap["reserved_usd"] == D("0.00")
    assert snap["available_usd"] == D("6.75")
    events = [e["event"] for e in ledger.audit_log]
    assert events == ["reserve", "settle", "release_remainder"]
    assert ledger.audit_log[-1]["amount_usd"] == "1.75"


def test_settle_with_zero_charge_releases_whole_hold():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("lint", "2.00")
    result = ledger.settle("lint", "0")
    assert result["released"] == D("2.00")
    assert ledger.snapshot()["available_usd"] == D("10.00")


def test_exact_cent_rounding_half_up():
    ledger = WorkflowCostLedger("1.00")
    assert ledger.reserve("a", D("0.005")) == D("0.01")
    assert ledger.reserve("b", D("0.004")) == D("0.00")
    assert ledger.reserve("c", D("0.015")) == D("0.02")
    result = ledger.settle("a", D("0.0049"))
    assert result["charged"] == D("0.00")
    assert result["released"] == D("0.01")


def test_cap_is_rounded_to_cents():
    ledger = WorkflowCostLedger(D("9.999"))
    assert ledger.snapshot()["cap_usd"] == D("10.00")


def test_decimal_arithmetic_has_no_float_drift():
    ledger = WorkflowCostLedger("1.00")
    for i in range(10):
        ledger.reserve(f"s{i}", "0.10")
    assert ledger.snapshot()["reserved_usd"] == D("1.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("extra", "0.01")


def test_reserve_up_to_exact_cap_is_allowed():
    ledger = WorkflowCostLedger("5.00")
    ledger.reserve("a", "5.00")
    assert ledger.snapshot()["available_usd"] == D("0.00")


def test_over_budget_refused_and_state_unchanged():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "7.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    snap = ledger.snapshot()
    assert snap["reserved_usd"] == D("7.00")
    assert [e["step_id"] for e in ledger.audit_log] == ["a"]


def test_over_budget_counts_settled_spend():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "8.00")
    ledger.settle("a", "8.00")
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "2.01")
    ledger.reserve("b", "2.00")
    assert ledger.snapshot()["available_usd"] == D("0.00")


def test_settle_above_reservation_refused():
    ledger = WorkflowCostLedger("10.00")
    ledger.reserve("a", "1.00")
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "1.01")
    # step is still open after the refusal
    assert ledger.settle("a", "1.00")["charged"] == D("1.00")


def test_zero_cap_refuses_any_positive_reservation():
    ledger = WorkflowCostLedger("0")
    with pytest.raises(OverBudgetError):
        ledger.reserve("a", "0.01")
    assert ledger.reserve("free", "0") == D("0.00")


@pytest.mark.parametrize("amount", [D("-0.01"), -1, "-2.50", D("-0.004")])
def test_negative_reservation_rejected(amount):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError, match="must not be negative"):
        ledger.reserve("a", amount)
    assert ledger.audit_log == []


@pytest.mark.parametrize("amount", [D("-0.01"), -1])
def test_negative_settlement_rejected(amount):
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    with pytest.raises(ValueError, match="must not be negative"):
        ledger.settle("a", amount)
    assert ledger.snapshot()["reserved_usd"] == D("2.00")


def test_negative_cap_rejected():
    with pytest.raises(ValueError, match="must not be negative"):
        WorkflowCostLedger("-1")


def test_float_amounts_rejected():
    with pytest.raises(TypeError):
        WorkflowCostLedger(10.0)
    ledger = WorkflowCostLedger("10")
    with pytest.raises(TypeError):
        ledger.reserve("a", 1.5)
    ledger.reserve("a", "1")
    with pytest.raises(TypeError):
        ledger.settle("a", 0.5)


def test_bool_amount_rejected():
    with pytest.raises(TypeError):
        WorkflowCostLedger(True)


def test_malformed_and_non_finite_amounts_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError, match="not a valid decimal"):
        ledger.reserve("a", "abc")
    with pytest.raises(ValueError, match="must be finite"):
        ledger.reserve("a", D("NaN"))
    with pytest.raises(ValueError, match="must be finite"):
        ledger.reserve("a", D("Infinity"))
    with pytest.raises(ValueError, match="too large"):
        ledger.reserve("a", D("1E+40"))


@pytest.mark.parametrize("step_id", ["", "   ", None, 3])
def test_invalid_step_id_rejected(step_id):
    ledger = WorkflowCostLedger("10")
    with pytest.raises(ValueError, match="step_id"):
        ledger.reserve(step_id, "1")


def test_duplicate_reservation_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")


def test_duplicate_reservation_rejected_after_settle_and_release():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.reserve("b", "1")
    ledger.release("b")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("b", "1")


def test_settling_unreserved_step_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("ghost", "1")
    assert ledger.audit_log == []


def test_releasing_unreserved_step_rejected():
    ledger = WorkflowCostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.release("ghost")


def test_settling_twice_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    ledger.settle("a", "1")
    with pytest.raises(InvalidTransitionError, match="already settled"):
        ledger.settle("a", "1")
    assert ledger.snapshot()["settled_usd"] == D("1.00")


def test_settling_released_step_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    assert ledger.release("a") == D("2.00")
    with pytest.raises(InvalidTransitionError, match="already released"):
        ledger.settle("a", "0")


def test_release_twice_rejected():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "2")
    ledger.release("a")
    with pytest.raises(InvalidTransitionError):
        ledger.release("a")


def test_release_returns_hold_to_budget():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "6")
    ledger.release("a")
    snap = ledger.snapshot()
    assert snap["reserved_usd"] == D("0.00")
    assert snap["available_usd"] == D("10.00")
    assert [e["event"] for e in ledger.audit_log] == ["reserve", "release"]


def test_audit_log_is_ordered_and_copied():
    ledger = WorkflowCostLedger("10")
    ledger.reserve("a", "1")
    ledger.reserve("b", "2")
    ledger.settle("a", "0.50")
    log = ledger.audit_log
    assert [e["seq"] for e in log] == [1, 2, 3, 4]
    assert [(e["event"], e["step_id"]) for e in log] == [
        ("reserve", "a"),
        ("reserve", "b"),
        ("settle", "a"),
        ("release_remainder", "a"),
    ]
    assert log[2]["amount_usd"] == "0.50"
    log[0]["event"] = "tampered"
    assert ledger.audit_log[0]["event"] == "reserve"


def test_snapshots_are_deterministic():
    def run():
        ledger = WorkflowCostLedger("20.00")
        ledger.reserve("a", "3.333")
        ledger.reserve("b", "4.445")
        ledger.settle("a", "3.10")
        return ledger.snapshot(), ledger.audit_log

    assert run() == run()


def test_rejected_operations_do_not_change_log():
    ledger = WorkflowCostLedger("5")
    ledger.reserve("a", "5")
    before = ledger.audit_log
    for call in (
        lambda: ledger.reserve("b", "0.01"),
        lambda: ledger.reserve("a", "1"),
        lambda: ledger.settle("zzz", "1"),
    ):
        with pytest.raises(ValueError):
            call()
    assert ledger.audit_log == before
