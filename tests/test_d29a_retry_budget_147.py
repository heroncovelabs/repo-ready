"""Unit tests for repo_ready.d29a_retry_budget_147."""

from __future__ import annotations

import pytest

from repo_ready.d29a_retry_budget_147 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    BudgetStatus,
    RetryBudget,
    RetryBudgetTracker,
)


def _tracker(**overrides: object) -> RetryBudgetTracker:
    params = {"service": "api", "max_retry_ratio": 0.5, "window_seconds": 10.0}
    params.update(overrides)
    return RetryBudgetTracker([RetryBudget(**params)])  # type: ignore[arg-type]


# --- RetryBudget validation -------------------------------------------------


def test_budget_defaults_and_normalises_numbers() -> None:
    budget = RetryBudget("api", 1, 5)
    assert budget.min_requests == 1
    assert budget.max_retry_ratio == 1.0
    assert isinstance(budget.max_retry_ratio, float)
    assert isinstance(budget.window_seconds, float)


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.01, float("nan"), float("inf")])
def test_budget_rejects_bad_ratio(ratio: float) -> None:
    with pytest.raises(ValueError):
        RetryBudget("api", ratio, 10)


@pytest.mark.parametrize("window", [0, -1, float("nan"), float("-inf")])
def test_budget_rejects_bad_window(window: float) -> None:
    with pytest.raises(ValueError):
        RetryBudget("api", 0.5, window)


@pytest.mark.parametrize("min_requests", [0, -3])
def test_budget_rejects_small_min_requests(min_requests: int) -> None:
    with pytest.raises(ValueError):
        RetryBudget("api", 0.5, 10, min_requests)


@pytest.mark.parametrize("service", ["", "   ", None, 3])
def test_budget_rejects_bad_service(service: object) -> None:
    with pytest.raises(ValueError):
        RetryBudget(service, 0.5, 10)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_retry_ratio", True),
        ("max_retry_ratio", "0.5"),
        ("window_seconds", None),
        ("min_requests", True),
        ("min_requests", 1.0),
    ],
)
def test_budget_rejects_wrong_types(field: str, value: object) -> None:
    params = {"service": "api", "max_retry_ratio": 0.5, "window_seconds": 10, "min_requests": 1}
    params[field] = value
    with pytest.raises(TypeError):
        RetryBudget(**params)  # type: ignore[arg-type]


# --- tracker construction ---------------------------------------------------


def test_empty_tracker_has_no_services_or_statuses() -> None:
    tracker = RetryBudgetTracker()
    assert tracker.services == ()
    assert tracker.statuses(0) == []


def test_services_are_sorted() -> None:
    tracker = RetryBudgetTracker(
        [RetryBudget("zeta", 0.5, 1), RetryBudget("alpha", 0.5, 1)]
    )
    assert tracker.services == ("alpha", "zeta")


def test_duplicate_budget_rejected() -> None:
    with pytest.raises(ValueError):
        RetryBudgetTracker([RetryBudget("api", 0.5, 1), RetryBudget("api", 0.2, 1)])


def test_non_budget_rejected() -> None:
    with pytest.raises(TypeError):
        RetryBudgetTracker([("api", 0.5, 1)])  # type: ignore[list-item]


# --- recording and status ---------------------------------------------------


def test_empty_window_is_closed_with_zero_ratio() -> None:
    status = _tracker().status("api", 100)
    assert status == BudgetStatus("api", 0, 0, 0.0, CIRCUIT_CLOSED)
    assert not status.is_open


def test_ratio_counts_only_window_events() -> None:
    tracker = _tracker()
    tracker.record("api", 1, True)  # outside window ending at 20
    tracker.record("api", 12, False)
    tracker.record("api", 15, True)
    tracker.record("api", 20, False)
    status = tracker.status("api", 20)
    assert status.requests == 3
    assert status.retries == 1
    assert status.retry_ratio == pytest.approx(1 / 3)
    assert status.circuit == CIRCUIT_CLOSED


def test_window_lower_bound_is_exclusive_and_upper_inclusive() -> None:
    tracker = _tracker()
    tracker.record("api", 10, True)  # exactly now - window: excluded
    tracker.record("api", 20, False)  # exactly now: included
    tracker.record("api", 25, True)  # future relative to now: excluded
    status = tracker.status("api", 20)
    assert (status.requests, status.retries) == (1, 0)


def test_circuit_opens_when_ratio_exceeds_budget() -> None:
    tracker = _tracker(max_retry_ratio=0.5)
    tracker.record("api", 1, True)
    tracker.record("api", 2, False)
    assert tracker.status("api", 2).circuit == CIRCUIT_CLOSED  # ratio == budget
    tracker.record("api", 3, True)
    status = tracker.status("api", 3)
    assert status.circuit == CIRCUIT_OPEN
    assert status.is_open
    assert status.retry_ratio == pytest.approx(2 / 3)


def test_min_requests_keeps_circuit_closed_on_thin_traffic() -> None:
    tracker = _tracker(min_requests=3)
    tracker.record("api", 1, True)
    tracker.record("api", 2, True)
    assert tracker.status("api", 2).circuit == CIRCUIT_CLOSED
    tracker.record("api", 3, True)
    assert tracker.status("api", 3).circuit == CIRCUIT_OPEN


def test_circuit_recovers_as_old_retries_leave_window() -> None:
    tracker = _tracker(max_retry_ratio=0.5, window_seconds=10)
    tracker.record("api", 1, True)
    tracker.record("api", 2, True)
    assert tracker.status("api", 5).circuit == CIRCUIT_OPEN
    tracker.record("api", 11, False)
    # At now=12 the window is (2, 12]: only the false record at 11 remains.
    assert tracker.status("api", 12).circuit == CIRCUIT_CLOSED


def test_out_of_order_records_give_same_result() -> None:
    events = [(5, True), (1, False), (3, True), (2, False)]
    forward = _tracker()
    backward = _tracker()
    for ts, retried in events:
        forward.record("api", ts, retried)
    for ts, retried in reversed(events):
        backward.record("api", ts, retried)
    assert forward.status("api", 6) == backward.status("api", 6)


def test_status_is_independent_of_query_order() -> None:
    tracker = _tracker(window_seconds=5)
    tracker.record("api", 1, True)
    tracker.record("api", 8, False)
    late = tracker.status("api", 9)
    early = tracker.status("api", 3)
    assert tracker.status("api", 9) == late
    assert early.requests == 1


def test_services_are_isolated() -> None:
    tracker = RetryBudgetTracker(
        [RetryBudget("a", 0.1, 10), RetryBudget("b", 0.9, 10)]
    )
    for ts in range(1, 4):
        tracker.record("a", ts, True)
        tracker.record("b", ts, False)
    assert tracker.status("a", 3).circuit == CIRCUIT_OPEN
    assert tracker.status("b", 3).circuit == CIRCUIT_CLOSED


def test_statuses_sorted_by_service() -> None:
    tracker = RetryBudgetTracker(
        [RetryBudget("b", 0.5, 10), RetryBudget("a", 0.5, 10)]
    )
    tracker.record("b", 1, True)
    names = [status.service for status in tracker.statuses(1)]
    assert names == ["a", "b"]


def test_unknown_service_rejected() -> None:
    tracker = _tracker()
    with pytest.raises(ValueError):
        tracker.record("missing", 1, False)
    with pytest.raises(ValueError):
        tracker.status("missing", 1)


@pytest.mark.parametrize("service", ["", None, 7])
def test_bad_service_name_rejected(service: object) -> None:
    tracker = _tracker()
    with pytest.raises(ValueError):
        tracker.status(service, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [True, "1", None])
def test_record_rejects_non_numeric_timestamp(timestamp: object) -> None:
    with pytest.raises(TypeError):
        _tracker().record("api", timestamp, False)  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf")])
def test_record_rejects_non_finite_timestamp(timestamp: float) -> None:
    with pytest.raises(ValueError):
        _tracker().record("api", timestamp, False)


@pytest.mark.parametrize("retried", [1, 0, None, "yes"])
def test_record_rejects_non_bool_retried(retried: object) -> None:
    with pytest.raises(TypeError):
        _tracker().record("api", 1, retried)  # type: ignore[arg-type]


def test_status_rejects_non_finite_now() -> None:
    with pytest.raises(ValueError):
        _tracker().status("api", float("nan"))
    with pytest.raises(TypeError):
        _tracker().status("api", None)  # type: ignore[arg-type]
