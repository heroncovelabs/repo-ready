"""Unit tests for the d29a-177 retry budget tracker."""

from __future__ import annotations

import math

import pytest

from repo_ready.d29a_retry_budget_177 import (
    BudgetStatus,
    RetryBudgetTracker,
    RetryRecord,
    ServiceBudget,
)


def _budget(**overrides: object) -> ServiceBudget:
    values: dict[str, object] = {
        "service": "api",
        "max_retry_ratio": 0.5,
        "window_seconds": 10.0,
        "min_requests": 2,
        "cooldown_seconds": 30.0,
    }
    values.update(overrides)
    return ServiceBudget(**values)  # type: ignore[arg-type]


def _rec(service: str, timestamp: float, is_retry: bool) -> RetryRecord:
    return RetryRecord(service=service, timestamp=timestamp, is_retry=is_retry)


# --- RetryRecord -----------------------------------------------------------


def test_record_happy_path_and_int_timestamp() -> None:
    record = RetryRecord(service="api", timestamp=3, is_retry=True)
    assert record.timestamp == 3
    assert record.is_retry is True


def test_record_zero_timestamp_is_allowed() -> None:
    assert RetryRecord(service="api", timestamp=0.0, is_retry=False).timestamp == 0.0


def test_from_mapping_happy_path() -> None:
    record = RetryRecord.from_mapping({"service": "api", "timestamp": 1.5, "is_retry": False})
    assert record == RetryRecord(service="api", timestamp=1.5, is_retry=False)


@pytest.mark.parametrize(
    "data",
    [
        {"service": "api", "timestamp": 1.0},
        {"service": "api", "timestamp": 1.0, "is_retry": True, "extra": 1},
        {},
    ],
)
def test_from_mapping_rejects_wrong_keys(data: dict) -> None:
    with pytest.raises(ValueError, match="malformed record"):
        RetryRecord.from_mapping(data)


@pytest.mark.parametrize("data", [None, ["api", 1.0, True], "api"])
def test_from_mapping_rejects_non_mapping(data: object) -> None:
    with pytest.raises(ValueError, match="mapping"):
        RetryRecord.from_mapping(data)  # type: ignore[arg-type]


@pytest.mark.parametrize("service", ["", "   ", None, 7])
def test_record_rejects_bad_service(service: object) -> None:
    with pytest.raises(ValueError, match="service"):
        RetryRecord(service=service, timestamp=1.0, is_retry=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [True, "1", None, math.nan, math.inf, -math.inf])
def test_record_rejects_bad_timestamp_type_or_value(timestamp: object) -> None:
    with pytest.raises(ValueError, match="timestamp"):
        RetryRecord(service="api", timestamp=timestamp, is_retry=True)  # type: ignore[arg-type]


def test_record_rejects_negative_timestamp() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RetryRecord(service="api", timestamp=-0.1, is_retry=True)


@pytest.mark.parametrize("is_retry", [1, 0, None, "yes"])
def test_record_rejects_non_bool_is_retry(is_retry: object) -> None:
    with pytest.raises(ValueError, match="is_retry"):
        RetryRecord(service="api", timestamp=1.0, is_retry=is_retry)  # type: ignore[arg-type]


# --- ServiceBudget ----------------------------------------------------------


def test_budget_defaults() -> None:
    budget = ServiceBudget(service="api", max_retry_ratio=0.2, window_seconds=5)
    assert budget.min_requests == 1
    assert budget.cooldown_seconds == 60.0


@pytest.mark.parametrize("ratio", [-0.01, 1.01, math.nan, True, "0.5"])
def test_budget_rejects_bad_ratio(ratio: object) -> None:
    with pytest.raises(ValueError, match="max_retry_ratio"):
        _budget(max_retry_ratio=ratio)


@pytest.mark.parametrize("ratio", [0.0, 1.0])
def test_budget_accepts_ratio_boundaries(ratio: float) -> None:
    assert _budget(max_retry_ratio=ratio).max_retry_ratio == ratio


@pytest.mark.parametrize("window", [0, -1, math.inf, False])
def test_budget_rejects_bad_window(window: object) -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        _budget(window_seconds=window)


@pytest.mark.parametrize("min_requests", [0, -3, 1.0, True])
def test_budget_rejects_bad_min_requests(min_requests: object) -> None:
    with pytest.raises(ValueError, match="min_requests"):
        _budget(min_requests=min_requests)


@pytest.mark.parametrize("cooldown", [0, -1, math.nan, None])
def test_budget_rejects_bad_cooldown(cooldown: object) -> None:
    with pytest.raises(ValueError, match="cooldown_seconds"):
        _budget(cooldown_seconds=cooldown)


def test_budget_rejects_bad_service() -> None:
    with pytest.raises(ValueError, match="service"):
        _budget(service=" ")


# --- RetryBudgetTracker: validation -----------------------------------------


def test_empty_tracker_has_no_statuses() -> None:
    assert RetryBudgetTracker().statuses(0.0) == ()


def test_tracker_rejects_non_budget_items() -> None:
    with pytest.raises(ValueError, match="ServiceBudget"):
        RetryBudgetTracker([{"service": "api"}])  # type: ignore[list-item]


def test_tracker_rejects_duplicate_services() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        RetryBudgetTracker([_budget(), _budget(max_retry_ratio=0.1)])


def test_record_rejects_unknown_service() -> None:
    tracker = RetryBudgetTracker([_budget()])
    with pytest.raises(ValueError, match="unknown service"):
        tracker.record(_rec("web", 1.0, True))


def test_record_rejects_non_record() -> None:
    tracker = RetryBudgetTracker([_budget()])
    with pytest.raises(ValueError, match="RetryRecord"):
        tracker.record(("api", 1.0, True))  # type: ignore[arg-type]


def test_status_rejects_unknown_and_malformed_service() -> None:
    tracker = RetryBudgetTracker([_budget()])
    with pytest.raises(ValueError, match="unknown service"):
        tracker.status("web", 1.0)
    with pytest.raises(ValueError, match="service"):
        tracker.status(None, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="service"):
        tracker.status(["api"], 1.0)  # type: ignore[arg-type]


def test_status_rejects_bad_now() -> None:
    tracker = RetryBudgetTracker([_budget()])
    with pytest.raises(ValueError, match="now"):
        tracker.status("api", math.nan)
    with pytest.raises(ValueError, match="now"):
        tracker.status("api", -1.0)


def test_record_rejects_out_of_order_timestamps() -> None:
    tracker = RetryBudgetTracker([_budget()])
    tracker.record(_rec("api", 5.0, False))
    with pytest.raises(ValueError, match="non-decreasing"):
        tracker.record(_rec("api", 4.9, False))


def test_status_rejects_now_before_latest_record() -> None:
    tracker = RetryBudgetTracker([_budget()])
    tracker.record(_rec("api", 5.0, False))
    with pytest.raises(ValueError, match="precede"):
        tracker.status("api", 4.0)


def test_equal_timestamps_are_accepted() -> None:
    tracker = RetryBudgetTracker([_budget(min_requests=1)])
    tracker.record(_rec("api", 2.0, False))
    tracker.record(_rec("api", 2.0, False))
    assert tracker.status("api", 2.0).requests == 2


# --- RetryBudgetTracker: behaviour ------------------------------------------


def test_empty_window_reports_zero_ratio() -> None:
    tracker = RetryBudgetTracker([_budget()])
    status = tracker.status("api", 0.0)
    assert status == BudgetStatus(
        service="api",
        requests=0,
        retries=0,
        retry_ratio=0.0,
        circuit_open=False,
        opened_at=None,
    )


def test_ratio_at_budget_does_not_open_circuit() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.5, min_requests=2)])
    tracker.record(_rec("api", 0.0, False))
    tracker.record(_rec("api", 1.0, True))
    status = tracker.status("api", 1.0)
    assert status.retry_ratio == 0.5
    assert status.circuit_open is False


def test_ratio_above_budget_opens_circuit_at_record_time() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.5, min_requests=2)])
    tracker.record(_rec("api", 0.0, False))
    tracker.record(_rec("api", 1.0, True))
    tracker.record(_rec("api", 2.0, True))
    status = tracker.status("api", 2.0)
    assert status.circuit_open is True
    assert status.opened_at == 2.0
    assert status.requests == 3
    assert status.retries == 2


def test_min_requests_gates_opening() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.5, min_requests=3)])
    tracker.record(_rec("api", 0.0, True))
    tracker.record(_rec("api", 1.0, True))
    assert tracker.status("api", 1.0).circuit_open is False
    tracker.record(_rec("api", 2.0, True))
    assert tracker.status("api", 2.0).circuit_open is True


def test_circuit_stays_open_during_cooldown_then_closes_and_resets() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.5, min_requests=1, cooldown_seconds=30)])
    tracker.record(_rec("api", 2.0, True))
    assert tracker.status("api", 2.0).circuit_open is True
    assert tracker.status("api", 31.9).circuit_open is True
    closed = tracker.status("api", 32.0)
    assert closed.circuit_open is False
    assert closed.opened_at is None
    assert closed.requests == 0


def test_open_circuit_does_not_reopen_with_new_opened_at() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.5, min_requests=1, cooldown_seconds=30)])
    tracker.record(_rec("api", 0.0, True))
    tracker.record(_rec("api", 5.0, True))
    assert tracker.status("api", 5.0).opened_at == 0.0


def test_record_after_cooldown_starts_fresh_window() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.5, min_requests=1, cooldown_seconds=10)])
    tracker.record(_rec("api", 0.0, True))
    tracker.record(_rec("api", 20.0, False))
    status = tracker.status("api", 20.0)
    assert status.circuit_open is False
    assert status.requests == 1
    assert status.retries == 0


def test_old_events_leave_the_sliding_window() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.9, min_requests=1, window_seconds=10)])
    tracker.record(_rec("api", 0.0, True))
    tracker.record(_rec("api", 1.0, False))
    assert tracker.status("api", 1.0).requests == 2
    # Event at exactly now - window is outside the window (half-open window).
    status = tracker.status("api", 10.0)
    assert status.requests == 1
    assert status.retries == 0


def test_status_ratio_reflects_only_window_contents() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.9, min_requests=1, window_seconds=10)])
    tracker.record(_rec("api", 0.0, True))
    tracker.record(_rec("api", 5.0, False))
    tracker.record(_rec("api", 6.0, False))
    status = tracker.status("api", 12.0)
    assert status.requests == 2
    assert status.retries == 0
    assert status.retry_ratio == 0.0


def test_services_are_tracked_independently() -> None:
    tracker = RetryBudgetTracker(
        [_budget(service="api", min_requests=1), _budget(service="web", min_requests=1)]
    )
    tracker.record(_rec("api", 1.0, True))
    tracker.record(_rec("web", 1.0, False))
    assert tracker.status("api", 1.0).circuit_open is True
    assert tracker.status("web", 1.0).circuit_open is False


def test_statuses_are_ordered_by_service_name() -> None:
    tracker = RetryBudgetTracker(
        [_budget(service="web", min_requests=1), _budget(service="api", min_requests=1)]
    )
    tracker.record(_rec("web", 1.0, False))
    names = [status.service for status in tracker.statuses(1.0)]
    assert names == ["api", "web"]


def test_statuses_for_budgets_without_records() -> None:
    tracker = RetryBudgetTracker([_budget(service="b"), _budget(service="a")])
    statuses = tracker.statuses(0.0)
    assert [s.service for s in statuses] == ["a", "b"]
    assert all(s.requests == 0 and not s.circuit_open for s in statuses)


def test_zero_ratio_budget_opens_on_first_retry() -> None:
    tracker = RetryBudgetTracker([_budget(max_retry_ratio=0.0, min_requests=1)])
    tracker.record(_rec("api", 0.0, False))
    assert tracker.status("api", 0.0).circuit_open is False
    tracker.record(_rec("api", 1.0, True))
    assert tracker.status("api", 1.0).circuit_open is True


def test_same_input_gives_same_output() -> None:
    def run() -> tuple[BudgetStatus, ...]:
        tracker = RetryBudgetTracker([_budget(min_requests=1)])
        for ts, flag in [(0.0, True), (1.0, False), (2.0, True), (3.0, True)]:
            tracker.record(_rec("api", ts, flag))
        return tracker.statuses(3.0)

    assert run() == run()
