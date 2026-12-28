"""Unit tests for repo_ready.d28f_retry_budget_247."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d28f_retry_budget_247 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CIRCUIT_STATES,
    BudgetStatus,
    CircuitTransition,
    RetryBudget,
    RetryRecord,
    circuit_transitions,
    evaluate_retry_budgets,
    parse_retry_records,
)


def rec(service: str, timestamp: float, is_retry: bool = False) -> RetryRecord:
    return RetryRecord(service=service, timestamp=timestamp, is_retry=is_retry)


def budget(
    service: str = "api",
    ratio: float = 0.5,
    window: float = 10,
    min_requests: int = 1,
) -> RetryBudget:
    return RetryBudget(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_requests=min_requests,
    )


# --- constants -----------------------------------------------------------


def test_circuit_states_constant() -> None:
    assert CIRCUIT_STATES == (CIRCUIT_CLOSED, CIRCUIT_OPEN)
    assert CIRCUIT_CLOSED == "closed"
    assert CIRCUIT_OPEN == "open"


# --- RetryRecord ---------------------------------------------------------


def test_record_happy_path_and_frozen() -> None:
    r = rec("api", 1.5, True)
    assert (r.service, r.timestamp, r.is_retry) == ("api", 1.5, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.service = "other"  # type: ignore[misc]


def test_record_accepts_zero_timestamp() -> None:
    assert rec("api", 0).timestamp == 0


@pytest.mark.parametrize("service", [None, 1, b"api"])
def test_record_rejects_non_string_service(service: object) -> None:
    with pytest.raises(TypeError):
        RetryRecord(service=service, timestamp=1, is_retry=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("service", ["", "   "])
def test_record_rejects_blank_service(service: str) -> None:
    with pytest.raises(ValueError):
        RetryRecord(service=service, timestamp=1, is_retry=False)


@pytest.mark.parametrize("timestamp", [True, "1", None])
def test_record_rejects_non_numeric_timestamp(timestamp: object) -> None:
    with pytest.raises(TypeError):
        RetryRecord(service="api", timestamp=timestamp, is_retry=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), float("-inf")])
def test_record_rejects_non_finite_timestamp(timestamp: float) -> None:
    with pytest.raises(ValueError):
        RetryRecord(service="api", timestamp=timestamp, is_retry=False)


def test_record_rejects_negative_timestamp() -> None:
    with pytest.raises(ValueError):
        RetryRecord(service="api", timestamp=-0.1, is_retry=False)


@pytest.mark.parametrize("is_retry", [0, 1, "yes", None])
def test_record_rejects_non_bool_is_retry(is_retry: object) -> None:
    with pytest.raises(TypeError):
        RetryRecord(service="api", timestamp=1, is_retry=is_retry)  # type: ignore[arg-type]


# --- RetryBudget ---------------------------------------------------------


def test_budget_defaults_and_boundaries() -> None:
    b = RetryBudget(service="api", max_retry_ratio=0, window_seconds=0.001)
    assert b.min_requests == 1
    assert RetryBudget("api", 1, 5, 3).max_retry_ratio == 1


def test_budget_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        budget().window_seconds = 3  # type: ignore[misc]


@pytest.mark.parametrize("ratio", [-0.01, 1.01, 2])
def test_budget_rejects_ratio_out_of_range(ratio: float) -> None:
    with pytest.raises(ValueError):
        budget(ratio=ratio)


@pytest.mark.parametrize("ratio", [True, "0.5", None])
def test_budget_rejects_non_numeric_ratio(ratio: object) -> None:
    with pytest.raises(TypeError):
        budget(ratio=ratio)  # type: ignore[arg-type]


@pytest.mark.parametrize("window", [0, -1, -0.5])
def test_budget_rejects_non_positive_window(window: float) -> None:
    with pytest.raises(ValueError):
        budget(window=window)


def test_budget_rejects_non_finite_window() -> None:
    with pytest.raises(ValueError):
        budget(window=float("inf"))


@pytest.mark.parametrize("min_requests", [0, -3])
def test_budget_rejects_small_min_requests(min_requests: int) -> None:
    with pytest.raises(ValueError):
        budget(min_requests=min_requests)


@pytest.mark.parametrize("min_requests", [True, 1.0, "2"])
def test_budget_rejects_non_int_min_requests(min_requests: object) -> None:
    with pytest.raises(TypeError):
        budget(min_requests=min_requests)  # type: ignore[arg-type]


def test_budget_rejects_blank_service() -> None:
    with pytest.raises(ValueError):
        budget(service="")
    with pytest.raises(TypeError):
        budget(service=None)  # type: ignore[arg-type]


# --- parse_retry_records -------------------------------------------------


def test_parse_happy_path_sorts_deterministically() -> None:
    raw = [
        {"service": "b", "timestamp": 2, "is_retry": False},
        {"service": "a", "timestamp": 2, "is_retry": True},
        {"service": "a", "timestamp": 1, "is_retry": False},
        {"service": "a", "timestamp": 2, "is_retry": False},
    ]
    parsed = parse_retry_records(raw)
    assert parsed == [
        rec("a", 1, False),
        rec("a", 2, False),
        rec("a", 2, True),
        rec("b", 2, False),
    ]


def test_parse_empty_input_returns_empty_list() -> None:
    assert parse_retry_records([]) == []


def test_parse_rejects_non_mapping() -> None:
    with pytest.raises(TypeError):
        parse_retry_records([["api", 1, False]])  # type: ignore[list-item]


def test_parse_rejects_missing_keys() -> None:
    with pytest.raises(ValueError, match="missing"):
        parse_retry_records([{"service": "api", "timestamp": 1}])


def test_parse_propagates_record_validation() -> None:
    with pytest.raises(TypeError):
        parse_retry_records([{"service": "api", "timestamp": 1, "is_retry": 1}])
    with pytest.raises(ValueError):
        parse_retry_records([{"service": "api", "timestamp": -1, "is_retry": False}])


# --- circuit_transitions -------------------------------------------------


def test_transitions_empty_records_yield_nothing() -> None:
    assert circuit_transitions([], budget()) == []


def test_transitions_no_retries_stay_closed() -> None:
    records = [rec("api", t) for t in range(5)]
    assert circuit_transitions(records, budget(ratio=0)) == []


def test_transitions_open_when_ratio_exceeded() -> None:
    records = [rec("api", 1, True), rec("api", 2, False)]
    # After t=1: 1/1 retries > 0.5 -> open. After t=2: 1/2 is not > 0.5 -> closed.
    assert circuit_transitions(records, budget(ratio=0.5, window=10)) == [
        CircuitTransition("api", 1, CIRCUIT_OPEN),
        CircuitTransition("api", 2, CIRCUIT_CLOSED),
    ]


def test_transitions_respect_min_requests() -> None:
    records = [rec("api", 1, True), rec("api", 2, True)]
    result = circuit_transitions(records, budget(ratio=0.5, window=10, min_requests=3))
    assert result == []


def test_transitions_close_when_window_expires() -> None:
    # Retry at t=0 opens the circuit; it leaves the window at t=10.
    records = [rec("api", 0, True)]
    assert circuit_transitions(records, budget(ratio=0.5, window=10)) == [
        CircuitTransition("api", 0, CIRCUIT_OPEN),
        CircuitTransition("api", 10, CIRCUIT_CLOSED),
    ]


def test_window_boundary_is_exclusive_at_start_inclusive_at_end() -> None:
    records = [rec("api", 0, True), rec("api", 10, False)]
    # At t=10 the window is (0, 10], so the retry at 0 is already gone.
    result = circuit_transitions(records, budget(ratio=0.5, window=10))
    assert result == [
        CircuitTransition("api", 0, CIRCUIT_OPEN),
        CircuitTransition("api", 10, CIRCUIT_CLOSED),
    ]


def test_transitions_ignore_other_services() -> None:
    records = [rec("other", 1, True), rec("api", 1, False)]
    assert circuit_transitions(records, budget(ratio=0.5)) == []


def test_transitions_reopen_after_second_burst() -> None:
    records = [
        rec("api", 0, True),
        rec("api", 20, False),
        rec("api", 21, True),
    ]
    result = circuit_transitions(records, budget(ratio=0.4, window=10))
    assert [t.state for t in result] == [
        CIRCUIT_OPEN,
        CIRCUIT_CLOSED,
        CIRCUIT_OPEN,
        CIRCUIT_CLOSED,
    ]
    assert [t.timestamp for t in result] == [0, 10, 21, 31]


def test_transitions_accept_unsorted_input_deterministically() -> None:
    forward = [rec("api", 1, True), rec("api", 2, False), rec("api", 3, True)]
    backward = list(reversed(forward))
    b = budget(ratio=0.5, window=10)
    assert circuit_transitions(forward, b) == circuit_transitions(backward, b)


def test_transitions_reject_invalid_inputs() -> None:
    with pytest.raises(TypeError):
        circuit_transitions([{"service": "api"}], budget())  # type: ignore[list-item]
    with pytest.raises(TypeError):
        circuit_transitions([], "budget")  # type: ignore[arg-type]


# --- evaluate_retry_budgets ----------------------------------------------


def test_evaluate_happy_path_counts_window() -> None:
    records = [
        rec("api", 1, True),
        rec("api", 5, False),
        rec("api", 9, True),
        rec("api", 0, True),  # outside (2, 12]
    ]
    result = evaluate_retry_budgets(records, [budget(ratio=0.5, window=10)], now=12)
    assert result == [
        BudgetStatus(
            service="api",
            total=2,
            retries=1,
            retry_ratio=0.5,
            max_retry_ratio=0.5,
            circuit=CIRCUIT_CLOSED,
        )
    ]


def test_evaluate_open_circuit() -> None:
    records = [rec("api", 4, True), rec("api", 5, True)]
    (status,) = evaluate_retry_budgets(records, [budget(ratio=0.5)], now=5)
    assert status.circuit == CIRCUIT_OPEN
    assert status.retry_ratio == 1.0


def test_evaluate_empty_inputs() -> None:
    assert evaluate_retry_budgets([], [], now=0) == []
    (status,) = evaluate_retry_budgets([], [budget()], now=3)
    assert (status.total, status.retries, status.retry_ratio) == (0, 0, 0.0)
    assert status.circuit == CIRCUIT_CLOSED


def test_evaluate_sorts_by_service_and_ignores_unbudgeted() -> None:
    records = [rec("zeta", 1, True), rec("alpha", 1, False), rec("mid", 1, True)]
    statuses = evaluate_retry_budgets(
        records, [budget("zeta"), budget("alpha")], now=1
    )
    assert [s.service for s in statuses] == ["alpha", "zeta"]
    assert statuses[0].total == 1
    assert statuses[1].circuit == CIRCUIT_OPEN


def test_evaluate_zero_ratio_budget_opens_on_any_retry() -> None:
    (status,) = evaluate_retry_budgets([rec("api", 1, True)], [budget(ratio=0)], now=1)
    assert status.circuit == CIRCUIT_OPEN


def test_evaluate_full_ratio_budget_never_opens() -> None:
    records = [rec("api", t, True) for t in range(5)]
    (status,) = evaluate_retry_budgets(records, [budget(ratio=1)], now=4)
    assert status.circuit == CIRCUIT_CLOSED


def test_evaluate_rejects_duplicate_budgets() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_retry_budgets([], [budget("api"), budget("api", ratio=0.1)], now=0)


def test_evaluate_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], ["api"], now=0)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        evaluate_retry_budgets([{"service": "api"}], [], now=0)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], [], now=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], [], now=-1)
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], [], now=float("nan"))
