from __future__ import annotations

import math

import pytest

from repo_ready.d30b_retry_budget_057 import (
    CircuitTransition,
    RetryEvent,
    ServiceBudget,
    evaluate_retry_budgets,
    parse_event,
    parse_events,
)


def rec(service: str, timestamp: float, retry: bool) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def test_empty_records_report_closed_budgets() -> None:
    report = evaluate_retry_budgets(
        [], [ServiceBudget("b", 0.2), ServiceBudget("a", 0.5)], window_s=10
    )
    assert report.now == 0.0
    assert report.transitions == ()
    assert [s.service for s in report.statuses] == ["a", "b"]
    assert all(s.attempts == 0 and s.retry_ratio == 0.0 for s in report.statuses)
    assert all(s.state == "closed" for s in report.statuses)


def test_empty_budgets_and_records() -> None:
    report = evaluate_retry_budgets([], [], window_s=1)
    assert report.statuses == () and report.transitions == ()


def test_circuit_opens_when_ratio_exceeds_budget() -> None:
    records = [rec("api", 1, False), rec("api", 2, True), rec("api", 3, True)]
    report = evaluate_retry_budgets(
        records, [ServiceBudget("api", 0.5, min_requests=2)], window_s=10
    )
    assert report.transitions == (
        CircuitTransition("api", 3.0, "open", pytest.approx(2 / 3)),
    )
    status = report.statuses[0]
    assert (status.attempts, status.retries, status.state) == (3, 2, "open")
    assert status.retry_ratio == pytest.approx(2 / 3)


def test_ratio_equal_to_budget_stays_closed() -> None:
    records = [rec("api", 1, False), rec("api", 2, True)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=10)
    assert report.transitions == ()
    assert report.statuses[0].retry_ratio == 0.5
    assert report.statuses[0].state == "closed"


def test_min_requests_gates_opening() -> None:
    records = [rec("api", 1, True), rec("api", 2, True)]
    budget = ServiceBudget("api", 0.0, min_requests=3)
    report = evaluate_retry_budgets(records, [budget], window_s=10)
    assert report.transitions == ()
    report = evaluate_retry_budgets(records + [rec("api", 3, True)], [budget], window_s=10)
    assert [t.timestamp for t in report.transitions] == [3.0]


def test_zero_ratio_budget_opens_on_first_retry() -> None:
    report = evaluate_retry_budgets(
        [rec("api", 0, True)], [ServiceBudget("api", 0.0)], window_s=5
    )
    assert report.statuses[0].state == "open"


def test_full_ratio_budget_never_opens() -> None:
    records = [rec("api", t, True) for t in range(5)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 1.0)], window_s=5)
    assert report.transitions == ()


def test_window_eviction_closes_circuit_at_now() -> None:
    records = [rec("api", 0, True), rec("api", 1, True)]
    report = evaluate_retry_budgets(
        records, [ServiceBudget("api", 0.5)], window_s=5, now=6
    )
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (0.0, "open"),
        (6.0, "closed"),
    ]
    assert report.statuses[0].attempts == 0
    assert report.now == 6.0


def test_window_lower_bound_is_exclusive() -> None:
    records = [rec("api", 0, True), rec("api", 5, False)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=5)
    status = report.statuses[0]
    assert (status.attempts, status.retries, status.state) == (1, 0, "closed")
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (0.0, "open"),
        (5.0, "closed"),
    ]


def test_recovery_after_successes_closes_circuit() -> None:
    records = [rec("api", 1, True), rec("api", 2, False), rec("api", 3, False)]
    report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.4)], window_s=100)
    assert [(t.timestamp, t.state) for t in report.transitions] == [
        (1.0, "open"),
        (3.0, "closed"),
    ]


def test_services_are_tracked_independently() -> None:
    records = [rec("a", 1, True), rec("b", 1, False), rec("b", 2, False)]
    report = evaluate_retry_budgets(
        records, [ServiceBudget("a", 0.5), ServiceBudget("b", 0.5)], window_s=10
    )
    states = {s.service: s.state for s in report.statuses}
    assert states == {"a": "open", "b": "closed"}


def test_same_timestamp_events_are_order_independent() -> None:
    budgets = [ServiceBudget("api", 0.5), ServiceBudget("db", 0.0)]
    records = [
        rec("api", 1, True),
        rec("api", 1, False),
        rec("db", 1, True),
        rec("api", 2, True),
    ]
    forward = evaluate_retry_budgets(records, budgets, window_s=10)
    backward = evaluate_retry_budgets(list(reversed(records)), budgets, window_s=10)
    assert forward == backward
    assert [(t.service, t.timestamp) for t in forward.transitions] == [
        ("db", 1.0),
        ("api", 2.0),
    ]


def test_transitions_sorted_by_timestamp_then_service() -> None:
    budgets = [ServiceBudget("z", 0.0), ServiceBudget("a", 0.0)]
    records = [rec("z", 1, True), rec("a", 1, True)]
    report = evaluate_retry_budgets(records, budgets, window_s=1, now=3)
    assert [(t.timestamp, t.service, t.state) for t in report.transitions] == [
        (1.0, "a", "open"),
        (1.0, "z", "open"),
        (3.0, "a", "closed"),
        (3.0, "z", "closed"),
    ]


def test_parse_events_sorts_and_converts() -> None:
    events = parse_events([rec("b", 2, False), rec("a", 2, True), rec("a", 1, False)])
    assert events == (
        RetryEvent("a", 1.0, False),
        RetryEvent("a", 2.0, True),
        RetryEvent("b", 2.0, False),
    )
    assert parse_events([]) == ()


@pytest.mark.parametrize(
    "record",
    [
        {"service": "api", "timestamp": 1},
        {"service": "api", "timestamp": 1, "retry": True, "extra": 1},
        rec("", 1, True),
        rec(" api", 1, True),
        rec("api\n", 1, True),
        rec("-api", 1, True),
        rec("a b", 1, True),
        rec("x" * 129, 1, True),
        rec("api", -1, True),
        rec("api", math.nan, True),
        rec("api", math.inf, True),
        rec("api", 10**400, True),
    ],
)
def test_parse_event_rejects_malformed_values(record: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        parse_event(record)


@pytest.mark.parametrize(
    "record",
    [
        ["api", 1, True],
        rec(None, 1, True),  # type: ignore[arg-type]
        rec("api", "1", True),  # type: ignore[arg-type]
        rec("api", True, True),  # type: ignore[arg-type]
        {"service": "api", "timestamp": 1, "retry": 1},
        {"service": "api", "timestamp": 1, "retry": "yes"},
    ],
)
def test_parse_event_rejects_wrong_types(record: object) -> None:
    with pytest.raises(TypeError):
        parse_event(record)  # type: ignore[arg-type]


def test_parse_event_error_mentions_index_not_value() -> None:
    with pytest.raises(ValueError, match="record 3") as excinfo:
        parse_event(rec("hunter2 secret", 1, True), 3)
    assert "hunter2" not in str(excinfo.value)


@pytest.mark.parametrize("records", ["abc", b"abc", None, {"a": 1}])
def test_parse_events_rejects_non_sequences(records: object) -> None:
    with pytest.raises(TypeError):
        parse_events(records)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"service": "", "max_retry_ratio": 0.5}, ValueError),
        ({"service": "api", "max_retry_ratio": -0.01}, ValueError),
        ({"service": "api", "max_retry_ratio": 1.01}, ValueError),
        ({"service": "api", "max_retry_ratio": math.nan}, ValueError),
        ({"service": "api", "max_retry_ratio": True}, TypeError),
        ({"service": "api", "max_retry_ratio": "0.5"}, TypeError),
        ({"service": "api", "max_retry_ratio": 0.5, "min_requests": 0}, ValueError),
        ({"service": "api", "max_retry_ratio": 0.5, "min_requests": 1.0}, TypeError),
        ({"service": "api", "max_retry_ratio": 0.5, "min_requests": True}, TypeError),
        ({"service": 5, "max_retry_ratio": 0.5}, TypeError),
    ],
)
def test_service_budget_validation(kwargs: dict[str, object], error: type) -> None:
    with pytest.raises(error):
        ServiceBudget(**kwargs)  # type: ignore[arg-type]


def test_service_budget_boundaries_accepted() -> None:
    assert ServiceBudget("a", 0).max_retry_ratio == 0
    assert ServiceBudget("a.b_c-1", 1.0, min_requests=1).min_requests == 1


@pytest.mark.parametrize("window_s", [0, -1, math.inf, math.nan])
def test_rejects_invalid_window_values(window_s: float) -> None:
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], [], window_s=window_s)


@pytest.mark.parametrize("window_s", [True, "10", None])
def test_rejects_invalid_window_types(window_s: object) -> None:
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], [], window_s=window_s)  # type: ignore[arg-type]


def test_rejects_now_before_latest_record() -> None:
    with pytest.raises(ValueError):
        evaluate_retry_budgets(
            [rec("api", 5, False)], [ServiceBudget("api", 0.5)], window_s=1, now=4
        )


@pytest.mark.parametrize("now", [math.nan, math.inf, -1])
def test_rejects_invalid_now(now: float) -> None:
    with pytest.raises(ValueError):
        evaluate_retry_budgets([], [], window_s=1, now=now)


def test_rejects_record_without_budget() -> None:
    with pytest.raises(ValueError):
        evaluate_retry_budgets([rec("api", 1, False)], [], window_s=1)


def test_rejects_duplicate_budgets() -> None:
    with pytest.raises(ValueError):
        evaluate_retry_budgets(
            [], [ServiceBudget("api", 0.5), ServiceBudget("api", 0.1)], window_s=1
        )


@pytest.mark.parametrize("budgets", [[{"service": "api"}], "api", None])
def test_rejects_malformed_budgets(budgets: object) -> None:
    with pytest.raises(TypeError):
        evaluate_retry_budgets([], budgets, window_s=1)  # type: ignore[arg-type]


def test_malformed_record_rejected_by_evaluate() -> None:
    with pytest.raises(ValueError, match="record 1"):
        evaluate_retry_budgets(
            [rec("api", 1, False), rec("api", -1, False)],
            [ServiceBudget("api", 0.5)],
            window_s=1,
        )
