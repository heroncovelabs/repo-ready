from decimal import Decimal, localcontext

import pytest

from repo_ready.dag_cost_ledger_m23_c11 import (
    CostLedger,
    DuplicateReservationError,
    LedgerError,
    OverBudgetError,
    UnreservedStepError,
)


def balances(ledger):
    return ledger.snapshot().to_dict()


def state(ledger):
    return ledger.snapshot(), ledger.released, ledger.audit_log


def test_new_ledger_snapshot():
    ledger = CostLedger(10)
    assert list(balances(ledger).items()) == [
        ("cap", "10.00"),
        ("reserved", "0.00"),
        ("settled", "0.00"),
        ("available", "10.00"),
    ]
    assert ledger.released == Decimal("0.00")
    assert ledger.audit_log == ()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.005", "0.01"), ("0.0049", "0.00"), ("2.675", "2.68"), ("1.004", "1.00")],
)
def test_amounts_round_half_up_to_cents(raw, expected):
    assert str(CostLedger("10").reserve("a", raw).amount) == expected


def test_cap_rounds_down():
    assert balances(CostLedger("10.009"))["cap"] == "10.00"


def test_repeated_cents_are_exact():
    ledger = CostLedger("0.30")
    for step in ("a", "b", "c"):
        ledger.reserve(step, "0.10")
        ledger.settle(step, "0.10")
    assert balances(ledger)["settled"] == "0.30"
    assert balances(ledger)["available"] == "0.00"


def test_large_amounts_ignore_caller_context():
    big = "123456789012345678901234567890.12"
    with localcontext() as context:
        context.prec = 3
        ledger = CostLedger(big)
        ledger.reserve("a", "0.01")
        assert balances(ledger)["available"] == "123456789012345678901234567890.11"


def test_partial_refund_on_settlement():
    ledger = CostLedger("10.00")
    ledger.reserve("a", "6.00")
    ledger.reserve("b", "1.00")
    entry = ledger.settle("a", "2.25")
    assert entry.released == Decimal("3.75")
    assert ledger.released == Decimal("3.75")
    assert balances(ledger) == {
        "cap": "10.00",
        "reserved": "1.00",
        "settled": "2.25",
        "available": "6.75",
    }


def test_zero_charge_releases_whole_hold():
    ledger = CostLedger("5")
    ledger.reserve("a", "5")
    assert ledger.settle("a", "-0").to_dict()["amount"] == "0.00"
    assert ledger.released == Decimal("5.00")
    assert balances(ledger)["available"] == "5.00"


def test_overrun_within_available_budget():
    ledger = CostLedger("10")
    ledger.reserve("a", "4")
    entry = ledger.settle("a", "10")
    assert entry.released == Decimal("0.00")
    assert balances(ledger)["available"] == "0.00"


def test_over_budget_reservation_is_refused():
    ledger = CostLedger("10")
    ledger.reserve("a", "7")
    before = state(ledger)
    with pytest.raises(OverBudgetError):
        ledger.reserve("b", "3.01")
    assert state(ledger) == before
    ledger.reserve("b", "3.00")
    assert balances(ledger)["available"] == "0.00"


def test_over_budget_settlement_keeps_hold_open():
    ledger = CostLedger("10")
    ledger.reserve("a", "4")
    ledger.reserve("b", "6")
    before = state(ledger)
    with pytest.raises(OverBudgetError):
        ledger.settle("a", "4.01")
    assert state(ledger) == before
    ledger.settle("a", "4")


def test_duplicate_reservation_open_or_settled():
    ledger = CostLedger("10")
    ledger.reserve("a", "1")
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    ledger.settle("a", "1")
    before = state(ledger)
    with pytest.raises(DuplicateReservationError):
        ledger.reserve("a", "1")
    assert state(ledger) == before


def test_settling_unreserved_or_settled_step():
    ledger = CostLedger("10")
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    ledger.reserve("a", "1")
    ledger.settle("a", "1")
    before = state(ledger)
    with pytest.raises(UnreservedStepError):
        ledger.settle("a", "1")
    assert state(ledger) == before
    assert issubclass(UnreservedStepError, LedgerError)


@pytest.mark.parametrize("bad", ["-1", "-0.001", Decimal("NaN"), "Infinity", "abc"])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError):
        CostLedger(bad)
    ledger = CostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("a", bad)
    ledger.reserve("a", "1")
    before = state(ledger)
    with pytest.raises(ValueError):
        ledger.settle("a", bad)
    assert state(ledger) == before


@pytest.mark.parametrize("bad", [1.5, True, None])
def test_invalid_types_are_rejected(bad):
    with pytest.raises(TypeError):
        CostLedger(bad)
    with pytest.raises(TypeError):
        CostLedger("10").reserve("a", bad)


def test_invalid_step_ids():
    ledger = CostLedger("10")
    with pytest.raises(ValueError):
        ledger.reserve("", "1")
    with pytest.raises(TypeError):
        ledger.settle(1, "1")


def test_audit_log_is_ordered_and_deterministic():
    def run():
        ledger = CostLedger("10")
        ledger.reserve("a", "3")
        ledger.settle("a", "1")
        return [entry.to_dict() for entry in ledger.audit_log]

    assert run() == run()
    assert run() == [
        {
            "sequence": 1,
            "action": "reserve",
            "step_id": "a",
            "amount": "3.00",
            "released": "0.00",
            "balances": {
                "cap": "10.00",
                "reserved": "3.00",
                "settled": "0.00",
                "available": "7.00",
            },
        },
        {
            "sequence": 2,
            "action": "settle",
            "step_id": "a",
            "amount": "1.00",
            "released": "2.00",
            "balances": {
                "cap": "10.00",
                "reserved": "0.00",
                "settled": "1.00",
                "available": "9.00",
            },
        },
    ]
